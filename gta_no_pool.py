import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import numpy as np
import os
import time
import threading
import subprocess
import shutil
import math

# ── Config ──────────────────────────────────────────────────────────────
ENC_DIM     = 1024
N_PATCHES   = 576          # unpooled: 24x24
PATCH_H     = 24
PATCH_W     = 24
PRED_DIM    = 768
PRED_DEPTH  = 16
PRED_HEADS  = 12
ACTION_DIM  = 14
MAX_SEQ     = 24

# Scaling factors from training (normalise raw mouse deltas / scroll)
DX_SCALE, DY_SCALE, SCROLL_SCALE = 1/84.0880, 1/12.7090, 1/5.0

# Checkpoint file (adjust path if needed)
CKPT_PATH = 'gta_streetjepa_FINAL_step_30k_0_4940.pt'

# Trained decoder checkpoint (adjust path if needed)
DECODER_CKPT_PATH = 'gta_sa_jepa_no_pool_decoder.pt'

# GUI colours
BG     = '#111111'
PANEL  = '#1c1c1c'
CARD   = '#272727'
ACCENT = '#4e7fff'
DIM    = '#666666'
BRIGHT = '#dddddd'
DANGER = '#cc4444'

# ── Model Architectures (unpooled) ─────────────────────────────────────
def get_1d_sincos(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = torch.arange(embed_dim // 2, dtype=torch.float32)
    omega = 1.0 / (10000 ** (omega / (embed_dim / 2)))
    pos   = pos.reshape(-1)
    out   = torch.einsum('m,d->md', pos, omega)
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

def build_2d_sincos_pe(embed_dim, h, w):
    assert embed_dim % 4 == 0
    half  = embed_dim // 2
    emb_y = get_1d_sincos(half, torch.arange(h, dtype=torch.float32))
    emb_x = get_1d_sincos(half, torch.arange(w, dtype=torch.float32))
    emb_y = emb_y.unsqueeze(1).expand(-1, w, -1)
    emb_x = emb_x.unsqueeze(0).expand(h, -1, -1)
    return torch.cat([emb_y, emb_x], dim=-1).reshape(h * w, embed_dim)

class FiLMBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.cond_mapper = nn.Linear(dim, dim * 2)

    def forward(self, x, action_emb):
        B, TN, D = x.shape
        _, T, _  = action_emb.shape
        N = TN // T
        stats = self.cond_mapper(action_emb).unsqueeze(2)
        gamma, beta = torch.chunk(stats, 2, dim=-1)
        x = x.view(B, T, N, D)
        x = x * (1 + gamma) + beta
        return x.view(B, TN, D)

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = dim // num_heads
        self.qkv  = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, attn_mask=None):
        B, N, D = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        x = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask.unsqueeze(0).unsqueeze(0) if attn_mask is not None else None,
            dropout_p=0.0,
        )
        return self.proj(x.transpose(1, 2).reshape(B, N, D))

class TransformerFiLMBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn  = MultiHeadSelfAttention(dim, num_heads)
        self.film1 = FiLMBlock(dim)
        self.norm2 = nn.LayerNorm(dim)
        mlp_dim    = int(dim * mlp_ratio)
        self.mlp   = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )
        self.film2 = FiLMBlock(dim)

    def forward(self, x, action_emb, attn_mask=None):
        x = x + self.film1(self.attn(self.norm1(x), attn_mask), action_emb)
        x = x + self.film2(self.mlp(self.norm2(x)), action_emb)
        return x

class ACPredictor(nn.Module):
    def __init__(self, enc_dim=ENC_DIM, pred_dim=PRED_DIM, depth=PRED_DEPTH,
                 num_heads=PRED_HEADS, action_dim=ACTION_DIM,
                 n_patches=N_PATCHES, patch_h=PATCH_H, patch_w=PATCH_W, max_seq=MAX_SEQ):
        super().__init__()
        self.pred_dim  = pred_dim
        self.n_patches = n_patches
        self.max_seq   = max_seq

        self.patch_proj     = nn.Linear(enc_dim, pred_dim)
        self.action_encoder = nn.Sequential(
            nn.Linear(action_dim, 256), nn.GELU(),
            nn.Linear(256, pred_dim), nn.LayerNorm(pred_dim)
        )

        spatial_pe = build_2d_sincos_pe(pred_dim, patch_h, patch_w)
        self.register_buffer('spatial_pe', spatial_pe.unsqueeze(0))
        self.temporal_emb = nn.Embedding(max_seq, pred_dim)

        self.blocks = nn.ModuleList([
            TransformerFiLMBlock(pred_dim, num_heads) for _ in range(depth)
        ])
        self.norm     = nn.LayerNorm(pred_dim)
        self.out_proj = nn.Linear(pred_dim, enc_dim)

        # Build causal mask (full size; we'll slice)
        self.register_buffer('causal_mask', self._build_causal_mask(max_seq, n_patches))
        self._init_weights()

    def _build_causal_mask(self, T, n_patches):
        total = T * n_patches
        mask = torch.full((total, total), float('-inf'))
        for t in range(T):
            mask[t*n_patches:(t+1)*n_patches, :(t+1)*n_patches] = 0.0
        return mask

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, z, a):
        B, T, N, _ = z.shape
        z_proj = self.patch_proj(z) + self.spatial_pe
        t_ids  = torch.arange(T, device=z.device)
        z_proj = z_proj + self.temporal_emb(t_ids).unsqueeze(0).unsqueeze(2)
        a_emb  = self.action_encoder(a)
        seq    = z_proj.reshape(B, T * N, self.pred_dim)
        mask   = self.causal_mask[:T*N, :T*N]
        for block in self.blocks:
            seq = block(seq, a_emb, attn_mask=mask)
        return self.out_proj(self.norm(seq).view(B, T, N, self.pred_dim))


# ── Frame Decoder (replaces PCA preview) ────────────────────────────────
class UpsamplingBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        g = lambda ch: 32 if ch >= 32 else ch
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
        )
    def forward(self, x):
        return self.net(x)

class FrameDecoder(nn.Module):
    def __init__(self, emb_dim=1024, grid_size=24):
        super().__init__()
        self.grid_size = grid_size
        self.proj = nn.Sequential(
            nn.Conv2d(emb_dim, 512, kernel_size=1),
            nn.GroupNorm(32, 512), nn.GELU(),
        )
        # 4 upsampling blocks: 24 → 48 → 96 → 192 → 384
        self.up = nn.ModuleList([
            UpsamplingBlock(512, 512),   # 24 → 48
            UpsamplingBlock(512, 256),   # 48 → 96
            UpsamplingBlock(256, 128),   # 96 → 192
            UpsamplingBlock(128,  64),   # 192 → 384
        ])
        self.to_rgb = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
    def forward(self, x):
        # x: [B, 576, 1024]  (576 = 24*24)
        B = x.shape[0]
        x = x.permute(0, 2, 1).view(B, 1024, self.grid_size, self.grid_size)
        x = self.proj(x)
        for block in self.up:
            x = block(x)
        return self.to_rgb(x)


# ── V‑JEPA Encoder (unpooled) ─────────────────────────────────────────
def load_vjepa21_encoder():
    encoder, _ = torch.hub.load(
        'facebookresearch/vjepa2',
        'vjepa2_1_vit_large_384',
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder

def encode_unpooled(encoder, pil_img, device):
    """Returns [1, 576, 1024] fp32 (no pooling)"""
    tf = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = tf(pil_img).unsqueeze(0).unsqueeze(2).float().to(device)  # [1,3,1,384,384]
    with torch.no_grad():
        feats = encoder(tensor)  # [1, 576, 1024]
    return feats.float()


# ── GUI Application ────────────────────────────────────────────────────
class WorldModelDecoder_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("World Model (Decoder preview) – Unpooled")
        self.root.configure(bg=BG)
        self.root.geometry("960x720")
        self.root.minsize(800, 600)
        self.root.resizable(True, True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # State
        self.is_recording    = False
        self.record_dir      = "temp_recording"
        self.frame_count     = 0
        self.emb_buffer      = []
        self.emb_frame_count = 0
        self.save_emb_var    = tk.BooleanVar(value=False)
        self.emb_stride_var  = tk.IntVar(value=1)

        self.latent_history = None
        self.is_running     = False
        self.step_count     = 0
        self.fps            = 0.0
        self.inferring      = False

        # Action state (14-dim)
        self.mouse_dx = 0.0
        self.mouse_dy = 0.0
        self.scroll   = 0.0
        self.key_state = [0.0] * (ACTION_DIM - 3)  # indices 3..13
        self.key_state_names = ['w','a','s','d','shift','ctrl','space','enter','tab','lmb','rmb']
        self.key_name_to_idx = {name: i for i, name in enumerate(self.key_state_names)}

        self.mouse_last = None

        self._build_ui()
        self._load_models()
        self._game_loop()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        SIDEBAR_W = 260
        sidebar = tk.Frame(self.root, bg=PANEL, width=SIDEBAR_W)
        sidebar.pack(side='right', fill='y')
        sidebar.pack_propagate(False)

        self.main_area = tk.Frame(self.root, bg='#0a0a0a')
        self.main_area.pack(side='left', fill='both', expand=True)

        self.viewport = tk.Label(self.main_area, bg='#0a0a0a', borderwidth=0)
        self.viewport.place(relx=0.5, rely=0.5, anchor='center')

        P = dict(padx=12)
        tk.Label(sidebar, text="World Model (Decoder)", bg=PANEL, fg=BRIGHT,
                 font=('Arial', 11, 'bold')).pack(anchor='w', pady=(14, 0), **P)
        self._sep(sidebar)

        self.load_btn = self._btn(sidebar, "Load Image", self._load_start_image)
        self.load_btn.configure(state='disabled')
        self.load_btn.pack(fill='x', pady=10, **P)

        self.rec_btn = self._btn(sidebar, "⏺ Start Recording", self._toggle_recording, color=ACCENT)
        self.rec_btn.pack(fill='x', pady=5, **P)

        # Embedding capture controls
        emb_row = tk.Frame(sidebar, bg=PANEL)
        emb_row.pack(fill='x', padx=12, pady=(2, 0))
        tk.Checkbutton(
            emb_row, text="Save embeddings", variable=self.save_emb_var,
            bg=PANEL, fg=DIM, selectcolor=CARD, activebackground=PANEL,
            activeforeground=BRIGHT, font=('Arial', 9), highlightthickness=0,
        ).pack(side='left')
        tk.Label(emb_row, text="stride:", bg=PANEL, fg=DIM, font=('Arial', 9)).pack(side='left', padx=(10,0))
        tk.Spinbox(
            emb_row, from_=1, to=64, textvariable=self.emb_stride_var,
            width=4, bg=CARD, fg=BRIGHT, buttonbackground=CARD,
            relief='flat', font=('Arial', 9), justify='center',
        ).pack(side='right')

        self._sep(sidebar)

        # D‑pad buttons (replaces joystick)
        tk.Label(sidebar, text="D-pad (mouse deltas)", bg=PANEL, fg=DIM,
                 font=('Arial', 9)).pack(anchor='w', pady=(8, 4), **P)
        self._build_dpad(sidebar)

        self._sep(sidebar)

        # LMB / RMB buttons
        mouse_frame = tk.Frame(sidebar, bg=PANEL)
        mouse_frame.pack(fill='x', pady=5, **P)
        self._make_mouse_button(mouse_frame, "LMB", 'lmb')
        self._make_mouse_button(mouse_frame, "RMB", 'rmb')

        # Scroll slider
        scroll_frame = tk.Frame(sidebar, bg=PANEL)
        scroll_frame.pack(fill='x', pady=5, **P)
        tk.Label(scroll_frame, text="Scroll:", bg=PANEL, fg=DIM, font=('Arial', 9)).pack(side='left')
        self.scroll_slider = tk.Scale(
            scroll_frame, from_=-5, to=5, resolution=0.5, orient='horizontal',
            length=100, bg=PANEL, fg=BRIGHT, troughcolor=CARD, highlightthickness=0,
            command=self._on_scroll_changed
        )
        self.scroll_slider.set(0)
        self.scroll_slider.pack(side='right', fill='x', expand=True)

        self._sep(sidebar)

        # Key toggles (WASD, Shift, Ctrl, Space, Enter, Tab)
        key_frame = tk.Frame(sidebar, bg=PANEL)
        key_frame.pack(fill='x', pady=5, **P)
        row_labels = ['W', 'A', 'S', 'D']
        for i, name in enumerate(row_labels):
            self._make_key_toggle(key_frame, name, name.lower(), i, 0)
        row2 = ['Shift', 'Ctrl', 'Space', 'Enter']
        for i, name in enumerate(row2):
            self._make_key_toggle(key_frame, name, name.lower(), i, 1)
        row3 = ['Tab']
        for i, name in enumerate(row3):
            self._make_key_toggle(key_frame, name, name.lower(), i, 2)

        self._sep(sidebar)

        # Stats
        tk.Label(sidebar, text="Stats", bg=PANEL, fg=DIM, font=('Arial', 9)).pack(anchor='w', pady=(8, 4), **P)
        self.stat_steps = self._stat(sidebar, "Steps")
        self.stat_fps   = self._stat(sidebar, "FPS")

        self._sep(sidebar)
        self._btn(sidebar, "Reset Session", self._reset_session, color=DANGER).pack(fill='x', pady=8, **P)

        # Global key bindings
        self.root.bind('<KeyPress>', self._on_key_press)
        self.root.bind('<KeyRelease>', self._on_key_release)
        self.root.bind('<Escape>', lambda e: self.root.destroy())
        self.root.bind('<Motion>', self._on_mouse_move)
        self.root.bind('<ButtonPress-1>', lambda e: self._set_key('lmb', 1.0))
        self.root.bind('<ButtonRelease-1>', lambda e: self._set_key('lmb', 0.0))
        self.root.bind('<ButtonPress-3>', lambda e: self._set_key('rmb', 1.0))
        self.root.bind('<ButtonRelease-3>', lambda e: self._set_key('rmb', 0.0))
        self.root.bind('<MouseWheel>', lambda e: setattr(self, 'scroll', self.scroll + e.delta/120.0 * 0.5))

    # ── D‑pad buttons ──────────────────────────────────────────────────
    def _build_dpad(self, parent):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(pady=4)
        bs = dict(bg=CARD, fg=BRIGHT, relief='flat', bd=0,
                  font=('Arial', 13), width=3, height=1, cursor='hand2')
        def mb(sym, dx, dy, r, c):
            b = tk.Button(f, text=sym, **bs)
            b.grid(row=r, column=c, padx=2, pady=2, ipadx=6, ipady=4)
            b.bind('<ButtonPress-1>',   lambda e, dx=dx, dy=dy: self._dpad_press(dx, dy))
            b.bind('<ButtonRelease-1>', lambda e: self._dpad_release())
            b.bind('<Enter>', lambda e: b.configure(bg='#383838'))
            b.bind('<Leave>', lambda e: b.configure(bg=CARD))
        mb('▲',  0,  1, 0, 1)
        mb('◀', -1,  0, 1, 0)
        tk.Label(f, bg=CARD, width=3, height=1).grid(row=1, column=1, padx=2, pady=2, ipadx=6, ipady=4)
        mb('▶',  1,  0, 1, 2)
        mb('▼',  0, -1, 2, 1)

    def _dpad_press(self, dx, dy):
        self.mouse_dx = dx
        self.mouse_dy = dy

    def _dpad_release(self):
        self.mouse_dx = 0.0
        self.mouse_dy = 0.0

    # ── Helpers ────────────────────────────────────────────────────────
    def _sep(self, parent):
        tk.Frame(parent, bg=CARD, height=1).pack(fill='x', pady=2)

    def _btn(self, parent, text, cmd, color=ACCENT):
        b = tk.Button(parent, text=text, command=cmd,
                      bg=CARD, fg=color, activebackground='#333333',
                      activeforeground=color, relief='flat', bd=0,
                      font=('Arial', 10), pady=6, cursor='hand2')
        b.bind('<Enter>', lambda e: b.configure(bg='#333333'))
        b.bind('<Leave>', lambda e: b.configure(bg=CARD))
        return b

    def _stat(self, parent, label):
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill='x', padx=12, pady=1)
        tk.Label(row, text=label, bg=PANEL, fg=DIM,
                 font=('Arial', 9), width=9, anchor='w').pack(side='left')
        v = tk.Label(row, text="—", bg=PANEL, fg=BRIGHT,
                     font=('Courier', 10), anchor='e')
        v.pack(side='right')
        return v

    def _make_key_toggle(self, parent, label, key_name, col, row):
        idx = self.key_name_to_idx[key_name]
        var = tk.BooleanVar(value=False)
        btn = tk.Checkbutton(
            parent, text=label, variable=var,
            bg=CARD, fg=BRIGHT, selectcolor='#1e3a8a',
            activebackground='#333333', activeforeground=BRIGHT,
            relief='flat', bd=0, font=('Arial', 9), width=6,
            command=lambda: self._key_toggle_changed(idx, var.get())
        )
        btn.grid(row=row, column=col, padx=2, pady=2, sticky='w')
        if not hasattr(self, '_key_checkbuttons'):
            self._key_checkbuttons = {}
        self._key_checkbuttons[idx] = (btn, var)

    def _key_toggle_changed(self, idx, val):
        self.key_state[idx] = 1.0 if val else 0.0

    def _make_mouse_button(self, parent, label, key_name):
        idx = self.key_name_to_idx[key_name]
        var = tk.BooleanVar(value=False)
        btn = tk.Checkbutton(
            parent, text=label, variable=var,
            bg=CARD, fg=BRIGHT, selectcolor='#1e3a8a',
            activebackground='#333333', activeforeground=BRIGHT,
            relief='flat', bd=0, font=('Arial', 9), width=6,
            command=lambda: self._key_toggle_changed(idx, var.get())
        )
        btn.pack(side='left', padx=5)
        if not hasattr(self, '_key_checkbuttons'):
            self._key_checkbuttons = {}
        self._key_checkbuttons[idx] = (btn, var)

    def _set_key(self, key_name, val):
        if key_name in self.key_name_to_idx:
            idx = self.key_name_to_idx[key_name]
            self.key_state[idx] = val
            if idx in self._key_checkbuttons:
                _, var = self._key_checkbuttons[idx]
                var.set(bool(val))

    def _on_scroll_changed(self, val):
        self.scroll = float(val)

    def _on_mouse_move(self, event):
        self.mouse_last = (event.x, event.y)  # unused but kept

    def _on_key_press(self, event):
        key = event.keysym.lower()
        mapping = {'w':'w','a':'a','s':'s','d':'d','shift':'shift','ctrl':'ctrl',
                   'space':'space','return':'enter','tab':'tab'}
        if key in mapping:
            self._set_key(mapping[key], 1.0)

    def _on_key_release(self, event):
        key = event.keysym.lower()
        mapping = {'w':'w','a':'a','s':'s','d':'d','shift':'shift','ctrl':'ctrl',
                   'space':'space','return':'enter','tab':'tab'}
        if key in mapping:
            self._set_key(mapping[key], 0.0)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------
    def _toggle_recording(self):
        if not self.is_recording:
            if os.path.exists(self.record_dir):
                shutil.rmtree(self.record_dir)
            os.makedirs(self.record_dir)
            self.is_recording    = True
            self.frame_count     = 0
            self.emb_buffer      = []
            self.emb_frame_count = 0
            self.rec_btn.configure(text="⏹ Stop & Save", fg=DANGER)
        else:
            self.is_recording = False
            self.rec_btn.configure(text="... Processing ...", state='disabled')
            threading.Thread(target=self._finalize_video, daemon=True).start()

    def _finalize_video(self):
        timestamp   = time.strftime("%Y%m%d-%H%M%S")
        os.makedirs('output', exist_ok=True)
        output_file = f"output/world_model_decoded_{timestamp}.mp4"
        cmd = [
            'ffmpeg', '-y', '-framerate', '10',
            '-i', f'{self.record_dir}/frame_%05d.png',
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', output_file
        ]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            print(f"Video saved: {output_file}")
        except Exception as e:
            print(f"FFmpeg error: {e}")

        if self.save_emb_var.get() and self.emb_buffer:
            emb_file = f"output/embeddings_{timestamp}.npz"
            try:
                stacked = np.stack(self.emb_buffer, axis=0)   # FIX: use stack, not concatenate
                stride  = max(1, self.emb_stride_var.get())
                np.savez_compressed(emb_file, embeddings=stacked, stride=np.array(stride))
                print(f"Embeddings saved: {emb_file}  shape={stacked.shape}  stride={stride}")
            except Exception as e:
                print(f"Embedding save error: {e}")
        self.emb_buffer = []

        shutil.rmtree(self.record_dir)
        self.root.after(0, lambda: self.rec_btn.configure(
            text="⏺ Start Recording", fg=ACCENT, state='normal'))

    # ------------------------------------------------------------------
    # Model Loading
    # ------------------------------------------------------------------
    def _load_models(self):
        def _load():
            self._status("Loading V-JEPA 2.1 encoder (CPU)…")
            self.encoder = load_vjepa21_encoder()

            self._status("Loading predictor…")
            self.predictor = ACPredictor().to(self.device)
            if os.path.exists(CKPT_PATH):
                data = torch.load(CKPT_PATH, map_location=self.device)
                state = data.get('model', data)
                state = {k.replace('module.', ''): v for k, v in state.items()}
                missing, unexpected = self.predictor.load_state_dict(state, strict=False)
                if missing:
                    self._status(f"⚠ Predictor missing keys: {missing[:3]}…")
                if unexpected:
                    self._status(f"⚠ Predictor unexpected keys: {unexpected[:3]}…")
                self._status(f"✓ Predictor loaded (step {data.get('step', '?')})")
            else:
                self._status(f"⚠ Checkpoint {CKPT_PATH} not found – random init")

            self.predictor.eval()

            self._status("Loading frame decoder…")
            self.decoder = FrameDecoder(emb_dim=ENC_DIM, grid_size=PATCH_H).to(self.device)
            if os.path.exists(DECODER_CKPT_PATH):
                dec_data = torch.load(DECODER_CKPT_PATH, map_location=self.device)
                dec_state = dec_data.get('model', dec_data)
                dec_state = {k.replace('module.', ''): v for k, v in dec_state.items()}
                missing, unexpected = self.decoder.load_state_dict(dec_state, strict=False)
                if missing:
                    self._status(f"⚠ Decoder missing keys: {missing[:3]}…")
                if unexpected:
                    self._status(f"⚠ Decoder unexpected keys: {unexpected[:3]}…")
                self._status("✓ Decoder loaded")
            else:
                self._status(f"⚠ Checkpoint {DECODER_CKPT_PATH} not found – random init")
            self.decoder.eval()
            for p in self.decoder.parameters():
                p.requires_grad_(False)

            self._status("Ready — load a starting image")
            self.root.after(0, lambda: self.load_btn.configure(state='normal'))

        threading.Thread(target=_load, daemon=True).start()

    # ------------------------------------------------------------------
    # Image Loading
    # ------------------------------------------------------------------
    def _load_start_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All", "*.*")])
        if not path:
            return

        img = Image.open(path).convert('RGB')
        self._status("Encoding initial frame…")

        self.encoder.to(self.device)
        with torch.no_grad():
            seed_emb = encode_unpooled(self.encoder, img, self.device)  # [1,576,1024]
        self.encoder.to('cpu')
        torch.cuda.empty_cache()

        self.latent_history = seed_emb.unsqueeze(1)   # [1,1,576,1024]
        self.step_count = 0
        self.is_running = True
        self._status("Go! Use D-pad, keys, and scroll to explore.")

        # Render first frame
        self._render_frame(seed_emb.squeeze(0))
        self._refresh_stats()

    # ------------------------------------------------------------------
    # Decoder Rendering
    # ------------------------------------------------------------------
    def _decode_to_pil(self, emb):
        """emb: [576,1024] tensor (any device) -> PIL.Image RGB, 384x384"""
        with torch.no_grad():
            z = emb.to(self.device).float().unsqueeze(0)   # [1,576,1024]
            out = self.decoder(z)                            # [1,3,384,384]
        arr = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        arr = (arr * 255).astype(np.uint8)
        return Image.fromarray(arr)

    def _render_frame(self, emb):
        # emb: [576,1024] on device
        img = self._decode_to_pil(emb)
        self.photo = ImageTk.PhotoImage(img)
        self.viewport.config(image=self.photo)

    # ------------------------------------------------------------------
    # Game Loop & Inference
    # ------------------------------------------------------------------
    def _game_loop(self):
        if self.is_running and not self.inferring and self.latent_history is not None:
            # Build action vector (14-dim)
            action = torch.zeros(ACTION_DIM, dtype=torch.float32, device=self.device)
            action[0] = self.mouse_dx * DX_SCALE
            action[1] = self.mouse_dy * DY_SCALE
            action[2] = self.scroll * SCROLL_SCALE
            for i, val in enumerate(self.key_state):
                action[3+i] = val

            self._step(action)

        self.root.after(16, self._game_loop)  # ~60 fps

    def _step(self, action):
        if self.latent_history is None or self.inferring:
            return
        self.inferring = True
        t0 = time.time()

        action = action.unsqueeze(0).unsqueeze(1)  # [1,1,14]

        with torch.no_grad():
            # Use only the last latent token
            last_z = self.latent_history[:, -1:]   # [1,1,576,1024]
            nxt = self.predictor(last_z, action)   # [1,1,576,1024]
            self.latent_history = torch.cat([self.latent_history, nxt], dim=1)[:, -MAX_SEQ:]
            next_emb = nxt.squeeze(1)  # [1,576,1024]

        self.fps = 1.0 / max(time.time() - t0, 1e-6)

        # Render via decoder
        self._render_frame(next_emb.squeeze(0))

        # Recording
        if self.is_recording:
            pil_img = self._decode_to_pil(next_emb.squeeze(0))
            pil_img.save(os.path.join(self.record_dir, f"frame_{self.frame_count:05d}.png"))
            self.frame_count += 1
            if self.save_emb_var.get():
                stride = max(1, self.emb_stride_var.get())
                if self.emb_frame_count % stride == 0:
                    self.emb_buffer.append(
                        next_emb.squeeze(0).cpu().float().numpy()  # [576,1024]
                    )
                self.emb_frame_count += 1

        self.step_count += 1
        self._refresh_stats()
        self.inferring = False

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _reset_session(self):
        self.latent_history = None
        self.is_running     = False
        self.step_count     = 0
        self.viewport.config(image='', text="Load an image to begin", fg=DIM)
        self.viewport.image = None
        self._refresh_stats()
        self._status("Session reset")

    def _status(self, msg):
        print(f"[Status] {msg}")

    def _refresh_stats(self):
        self.stat_steps.config(text=str(self.step_count))
        self.stat_fps.config(text=f"{self.fps:.1f}" if self.fps > 0 else "—")


# ── Run ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    root = tk.Tk()
    app = WorldModelDecoder_GUI(root)
    root.mainloop()