import tkinter as tk
from tkinter import ttk, filedialog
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

# -------------------- CONFIG --------------------
ENC_DIM     = 1024
N_PATCHES   = 144          # 12x12 pooled
PATCH_H     = 12
PATCH_W     = 12
PRED_DIM    = 1024
PRED_DEPTH  = 20
PRED_HEADS  = 16
ACTION_DIM  = 14           # GTA action vector: mouse_dx, dy, scroll, w,a,s,d,shift,ctrl,space,enter,tab,lmb,rmb
MAX_SEQ     = 48

# Scaling factors from training (normalise raw mouse deltas / scroll)
DX_SCALE, DY_SCALE, SCROLL_SCALE = 1, 1, 1

# Checkpoint files (adjust paths if needed)
PREDICTOR_CKPT = "gta_jepa_v2_roll_3_step_16250_loss_0_3126.pt"          # your trained predictor
DECODER_CKPT   = "gta_jepa_decoder.pt"  # your trained decoder

# -------------------- PREDICTOR (same architecture) --------------------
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

        base_mask = self._build_causal_mask(max_seq, n_patches)
        self.register_buffer('causal_mask', base_mask)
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


# -------------------- DECODER (same as before) --------------------
class UpsamplingBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):  # dropout removed for better quality
        super().__init__()
        g = lambda ch: 32 if ch >= 32 else ch
        self.net = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(g(out_ch), out_ch), nn.GELU(),
        )
    def forward(self, x): return self.net(x)

class FrameDecoder(nn.Module):
    GRID_H = GRID_W = 12
    def __init__(self, emb_dim=1024):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(emb_dim, 512, kernel_size=1), nn.GroupNorm(32, 512), nn.GELU()
        )
        self.up = nn.ModuleList([
            UpsamplingBlock(512, 512),   # 12 → 24
            UpsamplingBlock(512, 256),   # 24 → 48
            UpsamplingBlock(256, 128),   # 48 → 96
            UpsamplingBlock(128,  64),   # 96 → 192
            UpsamplingBlock(64,   32),   # 192 → 384
        ])
        self.to_rgb = nn.Sequential(
            nn.Conv2d(32, 3, kernel_size=3, padding=1), nn.Sigmoid(),
        )

    def forward(self, x):
        B = x.shape[0]
        x = x.permute(0, 2, 1).view(B, 1024, self.GRID_H, self.GRID_W)
        x = self.proj(x)
        for block in self.up: x = block(x)
        return self.to_rgb(x)


# -------------------- ENCODER HELPER --------------------
def load_vjepa21_encoder():
    encoder, _ = torch.hub.load(
        'facebookresearch/vjepa2',
        'vjepa2_1_vit_large_384',
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)
    return encoder

def encode_and_pool(encoder, pil_img, device):
    tf = T.Compose([
        T.Resize((384, 384)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor = tf(pil_img).unsqueeze(0).unsqueeze(2).float()
    tensor = tensor.to(device)

    with torch.no_grad():
        feats = encoder(tensor)   # [1, 576, 1024]

    feats = feats.permute(0, 2, 1)                        # [1, 1024, 576]
    feats = feats.view(1, 1024, 24, 24)                   # [1, 1024, 24, 24]
    feats = F.avg_pool2d(feats, kernel_size=2, stride=2)  # [1, 1024, 12, 12]
    feats = feats.view(1, 1024, 144)                      # [1, 1024, 144]
    feats = feats.permute(0, 2, 1)                        # [1, 144, 1024]

    return feats.half()


# -------------------- GUI APPLICATION --------------------
BG     = '#111111'
PANEL  = '#1c1c1c'
CARD   = '#272727'
ACCENT = '#4e7fff'
DIM    = '#666666'
BRIGHT = '#dddddd'
DANGER = '#cc4444'

class GTAWorldModelGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("GTA World Model Explorer")
        self.root.configure(bg=BG)
        self.root.geometry("960x720")
        self.root.minsize(800, 600)
        self.root.resizable(True, True)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # State
        self.is_recording   = False
        self.record_dir     = "temp_recording"
        self.frame_count    = 0
        self.emb_buffer     = []
        self.emb_frame_count = 0
        self.save_emb_var   = tk.BooleanVar(value=False)
        self.emb_stride_var = tk.IntVar(value=1)
        self.latent_history = None
        self.is_running     = False
        self.step_count     = 0
        self.fps            = 0.0
        self.inferring      = False

        # Joystick state
        self.joystick_dx = 0.0
        self.joystick_dy = 0.0
        self.joystick_active = False

        # Key toggle states (14-dim action vector components)
        self.key_states = [0.0] * ACTION_DIM
        self.scroll_value = 0.0

        # Dictionary to store checkbutton variables for keyboard sync
        self._key_checkbuttons = {}   # <--- FIX: initialize here

        # Build UI
        self._build_ui()
        self._load_models()
        self._game_loop()

    # -------------------- UI --------------------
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
        tk.Label(sidebar, text="GTA World Model", bg=PANEL, fg=BRIGHT,
                font=('Arial', 11, 'bold')).pack(anchor='w', pady=(14, 0), **P)
        self._sep(sidebar)

        self.load_btn = self._btn(sidebar, "Load Image", self._load_start_image)
        self.load_btn.configure(state='disabled')
        self.load_btn.pack(fill='x', pady=10, **P)

        self.rec_btn = self._btn(sidebar, "⏺ Start Recording", self._toggle_recording, color=ACCENT)
        self.rec_btn.pack(fill='x', pady=5, **P)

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

        # ---- Joystick (draggable D-pad) ----
        joy_frame = tk.Frame(sidebar, bg=PANEL)
        joy_frame.pack(pady=8, **P)
        self.joystick_canvas = tk.Canvas(joy_frame, width=120, height=120, bg=CARD, highlightthickness=0)
        self.joystick_canvas.pack()
        cx, cy = 60, 60
        self.joystick_cx = cx
        self.joystick_cy = cy
        self.joystick_radius = 40
        self.joystick_canvas.create_oval(cx-self.joystick_radius, cy-self.joystick_radius,
                                         cx+self.joystick_radius, cy+self.joystick_radius,
                                         outline=DIM, width=2)
        self.joystick_handle = self.joystick_canvas.create_oval(cx-10, cy-10, cx+10, cy+10,
                                                                fill=ACCENT, outline='')
        self.joystick_canvas.bind('<Button-1>', self._joystick_start)
        self.joystick_canvas.bind('<B1-Motion>', self._joystick_move)
        self.joystick_canvas.bind('<ButtonRelease-1>', self._joystick_release)
        tk.Label(joy_frame, text="Drag to steer", bg=PANEL, fg=DIM, font=('Arial', 8)).pack(pady=(2,0))

        self._sep(sidebar)

        # ---- Scroll control ----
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

        # ---- Key toggles (grid) ----
        key_frame = tk.Frame(sidebar, bg=PANEL)
        key_frame.pack(fill='x', pady=5, **P)
        # Row 1: W, A, S, D
        self._make_key_toggle(key_frame, "W", 0, 3, 0)
        self._make_key_toggle(key_frame, "A", 1, 4, 1)
        self._make_key_toggle(key_frame, "S", 2, 5, 2)
        self._make_key_toggle(key_frame, "D", 3, 6, 3)

        # Row 2: Shift, Ctrl, Space, Enter
        self._make_key_toggle(key_frame, "Shift", 4, 7, 0)
        self._make_key_toggle(key_frame, "Ctrl",  5, 8, 1)
        self._make_key_toggle(key_frame, "Space", 6, 9, 2)
        self._make_key_toggle(key_frame, "Enter", 7, 10, 3)

        # Row 3: Tab, LMB, RMB
        self._make_key_toggle(key_frame, "Tab", 8, 11, 0)
        self._make_key_toggle(key_frame, "LMB", 9, 12, 1)
        self._make_key_toggle(key_frame, "RMB", 10, 13, 2)

        self._sep(sidebar)

        # ---- Stats ----
        tk.Label(sidebar, text="Stats", bg=PANEL, fg=DIM, font=('Arial', 9)).pack(anchor='w', pady=(8, 4), **P)
        self.stat_steps = self._stat(sidebar, "Steps")
        self.stat_fps   = self._stat(sidebar, "FPS")

        self._sep(sidebar)
        self._btn(sidebar, "Reset Session", self._reset_session, color=DANGER).pack(fill='x', pady=8, **P)

        # Global key bindings (for toggles via keyboard too)
        self.root.bind('<KeyPress>', self._on_key_press)
        self.root.bind('<KeyRelease>', self._on_key_release)
        self.root.bind('<Escape>', lambda e: self.root.destroy())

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

    def _make_key_toggle(self, parent, label, idx, action_idx, col):
        # action_idx is the index in the 14-dim vector
        var = tk.BooleanVar(value=False)
        btn = tk.Checkbutton(
            parent, text=label, variable=var,
            bg=CARD, fg=BRIGHT, selectcolor='#1e3a8a',
            activebackground='#333333', activeforeground=BRIGHT,
            relief='flat', bd=0, font=('Arial', 9), width=6,
            command=lambda: self._key_toggle_changed(action_idx, var.get())
        )
        btn.grid(row=idx//4, column=col, padx=2, pady=2, sticky='w')
        self._key_checkbuttons[action_idx] = (btn, var)

    def _key_toggle_changed(self, idx, val):
        self.key_states[idx] = 1.0 if val else 0.0

    # -------------------- Joystick callbacks --------------------
    def _joystick_start(self, event):
        self.joystick_active = True
        self._joystick_move(event)

    def _joystick_move(self, event):
        if not self.joystick_active:
            return
        cx, cy = self.joystick_cx, self.joystick_cy
        dx = event.x - cx
        dy = event.y - cy
        dist = math.hypot(dx, dy)
        max_r = self.joystick_radius
        if dist > max_r:
            dx = dx / dist * max_r
            dy = dy / dist * max_r
            dist = max_r
        if dist > 1:
            self.joystick_dx = (dx / max_r) if max_r > 0 else 0.0
            self.joystick_dy = (dy / max_r) if max_r > 0 else 0.0
        else:
            self.joystick_dx = 0.0
            self.joystick_dy = 0.0
        new_x = cx + dx
        new_y = cy + dy
        self.joystick_canvas.coords(self.joystick_handle, new_x-10, new_y-10, new_x+10, new_y+10)

    def _joystick_release(self, event):
        self.joystick_active = False
        self.joystick_dx = 0.0
        self.joystick_dy = 0.0
        cx, cy = self.joystick_cx, self.joystick_cy
        self.joystick_canvas.coords(self.joystick_handle, cx-10, cy-10, cx+10, cy+10)

    def _on_scroll_changed(self, val):
        self.scroll_value = float(val)

    # -------------------- Keyboard binding for toggles --------------------
    def _on_key_press(self, event):
        key = event.keysym.lower()
        mapping = {
            'w': 3, 'a': 4, 's': 5, 'd': 6,
            'shift': 7, 'ctrl': 8, 'space': 9,
            'enter': 10, 'tab': 11,
        }
        if key in mapping:
            idx = mapping[key]
            self.key_states[idx] = 1.0
            if idx in self._key_checkbuttons:
                _, var = self._key_checkbuttons[idx]
                var.set(True)

    def _on_key_release(self, event):
        key = event.keysym.lower()
        mapping = {
            'w': 3, 'a': 4, 's': 5, 'd': 6,
            'shift': 7, 'ctrl': 8, 'space': 9,
            'enter': 10, 'tab': 11,
        }
        if key in mapping:
            idx = mapping[key]
            self.key_states[idx] = 0.0
            if idx in self._key_checkbuttons:
                _, var = self._key_checkbuttons[idx]
                var.set(False)

    # -------------------- Recording --------------------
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
        output_file = f"output/world_model_{timestamp}.mp4"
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
                stacked = np.concatenate(self.emb_buffer, axis=0)
                stride  = max(1, self.emb_stride_var.get())
                np.savez_compressed(emb_file, embeddings=stacked, stride=np.array(stride))
                print(f"Embeddings saved: {emb_file}  shape={stacked.shape}  stride={stride}")
            except Exception as e:
                print(f"Embedding save error: {e}")
        self.emb_buffer = []

        shutil.rmtree(self.record_dir)
        self.root.after(0, lambda: self.rec_btn.configure(
            text="⏺ Start Recording", fg=ACCENT, state='normal'))

    # -------------------- Model Loading --------------------
    def _load_models(self):
        def _load():
            self._status("Loading V-JEPA 2.1 encoder (CPU)…")
            self.encoder = load_vjepa21_encoder()

            self._status("Loading predictor…")
            self.predictor = ACPredictor().to(self.device).half()

            self._status("Loading decoder…")
            self.decoder = FrameDecoder().to(self.device).half()

            for name, model, ckpt in [
                ('Predictor', self.predictor, PREDICTOR_CKPT),
                ('Decoder',   self.decoder,   DECODER_CKPT),
            ]:
                if os.path.exists(ckpt):
                    data = torch.load(ckpt, map_location=self.device)
                    state = data.get('model', data)
                    # Remove 'module.' prefix if present
                    state = {k.replace('module.', ''): v for k, v in state.items()}
                    # Load with strict=False to ignore missing keys (like causal_mask)
                    missing, unexpected = model.load_state_dict(state, strict=False)
                    if missing:
                        self._status(f"⚠ {name}: missing keys: {missing[:3]}… (ignored)")
                    if unexpected:
                        self._status(f"⚠ {name}: unexpected keys: {unexpected[:3]}… (ignored)")
                    self._status(f"✓ {name} loaded")
                else:
                    self._status(f"⚠ {name} weights not found — random init")

            self.predictor.eval()
            self.decoder.eval()
            self._status("Ready — load a starting image")
            self.root.after(0, lambda: self.load_btn.configure(state='normal'))

        threading.Thread(target=_load, daemon=True).start()

    # -------------------- Image Loading --------------------
    def _load_start_image(self):
        path = filedialog.askopenfilename(
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.webp"), ("All", "*.*")])
        if not path: return

        img = Image.open(path).convert('RGB')
        self._status("Encoding initial frame…")

        self.encoder.to(self.device)
        with torch.no_grad():
            seed_emb = encode_and_pool(self.encoder, img, self.device)
        self.encoder.to('cpu')
        torch.cuda.empty_cache()

        self.latent_history = seed_emb.unsqueeze(1)
        self.step_count     = 0
        self.is_running     = True
        self._status("Go! Use joystick and keys to explore")

        self.root.update_idletasks()
        vw = max(self.viewport.winfo_width(),  400)
        vh = max(self.viewport.winfo_height(), 400)
        preview = img.copy()
        preview.thumbnail((vw, vh), Image.Resampling.LANCZOS)
        canvas = Image.new('RGB', (vw, vh), (10, 10, 10))
        canvas.paste(preview, ((vw - preview.width) // 2, (vh - preview.height) // 2))
        self._show(canvas)
        self._refresh_stats()

    # -------------------- Main Loop --------------------
    def _game_loop(self):
        if self.is_running and not self.inferring and self.latent_history is not None:
            action = torch.zeros(ACTION_DIM, dtype=torch.float16, device=self.device)
            action[0] = self.joystick_dx * DX_SCALE
            action[1] = self.joystick_dy * DY_SCALE
            action[2] = self.scroll_value * SCROLL_SCALE
            for i in range(3, ACTION_DIM):
                action[i] = self.key_states[i]

            self._step(action)

        self.root.after(16, self._game_loop)

    def _step(self, action):
        if self.latent_history is None or self.inferring:
            return
        self.inferring = True
        t0 = time.time()

        action = action.unsqueeze(0).unsqueeze(1)  # [1, 1, 14]

        with torch.no_grad():
            # ctx = self.latent_history[:, -MAX_SEQ:]
            # nxt = self.predictor(ctx, action)
            # next_emb = nxt[:, -1:]

            nxt = self.predictor(self.latent_history[:, -1:], action)   # [1, 1, 144, 1024]
            next_emb = nxt                                               # already the next token

            self.latent_history = torch.cat([self.latent_history, next_emb], dim=1)[:, -MAX_SEQ:]
            recon = self.decoder(next_emb.squeeze(1))

        self.fps = 1.0 / max(time.time() - t0, 1e-6)
        img_np   = recon.squeeze(0).cpu().clamp(0, 1).permute(1, 2, 0).float().numpy()
        pil      = Image.fromarray((img_np * 255).astype(np.uint8))

        if self.is_recording:
            pil.save(os.path.join(self.record_dir, f"frame_{self.frame_count:05d}.png"))
            self.frame_count += 1
            if self.save_emb_var.get():
                stride = max(1, self.emb_stride_var.get())
                if self.emb_frame_count % stride == 0:
                    self.emb_buffer.append(
                        next_emb.squeeze(1).cpu().float().numpy()
                    )
                self.emb_frame_count += 1

        vw, vh = self.main_area.winfo_width(), self.main_area.winfo_height()
        scale  = min(vw / 384, vh / 384) * 0.9
        target = (int(384 * scale), int(384 * scale))
        if target[0] > 10:
            self._show(pil.resize(target, Image.Resampling.BILINEAR))

        self.step_count += 1
        self._refresh_stats()
        self.inferring = False

    # -------------------- Helpers --------------------
    def _reset_session(self):
        self.latent_history = None
        self.is_running     = False
        self.step_count     = 0
        self.viewport.configure(image='', text="Load an image to begin", fg=DIM)
        self.viewport.image = None
        self._refresh_stats()
        self._status("Session reset")

    def _show(self, pil_img):
        tk_img = ImageTk.PhotoImage(pil_img)
        self.viewport.configure(image=tk_img)
        self.viewport.image = tk_img

    def _status(self, msg):
        print(f"[Status] {msg}")

    def _refresh_stats(self):
        self.stat_steps.configure(text=str(self.step_count))
        self.stat_fps.configure(text=f"{self.fps:.1f}" if self.fps > 0 else "—")


# -------------------- Run --------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = GTAWorldModelGUI(root)
    root.mainloop()