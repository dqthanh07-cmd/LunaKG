"""
Giao diện đồ họa (GUI) trực quan cho ProPainter Watermark Remover trên Windows.
- Sử dụng Tkinter thuần (có sẵn trong Python, không cần cài đặt thêm PyQt/PySide).
- Cho phép người dùng chọn video, xem khung hình và dùng chuột vẽ khung chọn logo/watermark trực quan.
- Chạy tiến trình nền không làm treo giao diện.
- Xuất file video sạch giữ nguyên âm thanh 100%.
"""

import os
import sys
import threading
import subprocess
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

BASE_DIR = Path(__file__).resolve().parent
CLEAN_SCRIPT = BASE_DIR / "clean_watermark.py"

class WatermarkRemoverApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ProPainter Video Watermark Remover — AI Inpainting")
        self.geometry("960x720")
        self.minsize(800, 600)
        self.configure(bg="#0c0e17")

        self.video_path = None
        self.first_frame_path = None
        self.orig_w = 0
        self.orig_h = 0
        self.scale_x = 1.0
        self.scale_y = 1.0

        # Coordinates for selection box
        self.start_x = None
        self.start_y = None
        self.rect_id = None
        self.sel_box = None  # (x, y, w, h) in original video resolution

        self.setup_ui()

    def setup_ui(self):
        # Header
        header_frame = tk.Frame(self, bg="#13172b", pady=10, padx=15)
        header_frame.pack(fill=tk.X)

        title_lbl = tk.Label(header_frame, text="PROPAINTER VIDEO WATERMARK REMOVER", 
                             font=("Segoe UI", 13, "bold"), fg="#c4b5fd", bg="#13172b")
        title_lbl.pack(side=tk.LEFT)

        subtitle_lbl = tk.Label(header_frame, text="— AI Dual-Domain Inpainting (ICCV 2023)", 
                                font=("Segoe UI", 10, "italic"), fg="#94a3b8", bg="#13172b")
        subtitle_lbl.pack(side=tk.LEFT, padx=8)

        # Top Control Bar (Select video & Corner presets)
        top_bar = tk.Frame(self, bg="#0c0e17", pady=10, padx=15)
        top_bar.pack(fill=tk.X)

        btn_browse = tk.Button(top_bar, text="📁 Chọn Video...", font=("Segoe UI", 10, "bold"), 
                               bg="#7c3aed", fg="white", activebackground="#6d28d9", activeforeground="white",
                               padx=15, pady=6, relief=tk.FLAT, cursor="hand2", command=self.browse_video)
        btn_browse.pack(side=tk.LEFT)

        self.lbl_file = tk.Label(top_bar, text="Chưa chọn video nào. Hãy bấm 'Chọn Video...' để bắt đầu.", 
                                 font=("Segoe UI", 9), fg="#94a3b8", bg="#0c0e17")
        self.lbl_file.pack(side=tk.LEFT, padx=12)

        # Quick corner buttons
        corner_frame = tk.Frame(top_bar, bg="#0c0e17")
        corner_frame.pack(side=tk.RIGHT)
        
        lbl_corner = tk.Label(corner_frame, text="Chọn nhanh góc:", font=("Segoe UI", 9), fg="#94a3b8", bg="#0c0e17")
        lbl_corner.pack(side=tk.LEFT, padx=5)

        for name, text in [("top-right", "↗ Trên-Phải"), ("top-left", "↖ Trên-Trái"), 
                           ("bottom-right", "↘ Dưới-Phải"), ("bottom-left", "↙ Dưới-Trái")]:
            b = tk.Button(corner_frame, text=text, font=("Segoe UI", 8), bg="#1e2238", fg="#e2e8f0",
                          padx=6, pady=3, relief=tk.FLAT, cursor="hand2",
                          command=lambda c=name: self.set_preset_corner(c))
            b.pack(side=tk.LEFT, padx=2)

        # Main Workspace: Canvas for video frame & drawing bounding box
        mid_frame = tk.Frame(self, bg="#080910", padx=15, pady=5)
        mid_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(mid_frame, bg="#05060a", highlightthickness=1, highlightbackground="#334155")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<ButtonPress-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        self.canvas_text = self.canvas.create_text(400, 200, text="Khung hình video sẽ hiển thị tại đây.\nBạn có thể dùng chuột kéo vẽ ô vuông bao quanh Logo/Watermark cần xóa.", 
                                                  fill="#64748b", font=("Segoe UI", 11), justify=tk.CENTER)

        # Bottom Bar: Coordinates, Action Button, Progress Log
        bottom_bar = tk.Frame(self, bg="#13172b", pady=10, padx=15)
        bottom_bar.pack(fill=tk.X)

        self.lbl_coords = tk.Label(bottom_bar, text="Vùng chọn: Chưa có (Kéo chuột trên video hoặc chọn góc)", 
                                   font=("Segoe UI", 9, "bold"), fg="#38bdf8", bg="#13172b")
        self.lbl_coords.pack(side=tk.LEFT)

        self.btn_process = tk.Button(bottom_bar, text="✨ BẮT ĐẦU XÓA WATERMARK & XUẤT FILE", 
                                     font=("Segoe UI", 10, "bold"), bg="#10b981", fg="white", 
                                     activebackground="#059669", activeforeground="white",
                                     padx=20, pady=6, relief=tk.FLAT, cursor="hand2", state=tk.DISABLED,
                                     command=self.start_processing)
        self.btn_process.pack(side=tk.RIGHT)

        # Log & Status
        self.lbl_status = tk.Label(self, text="Sẵn sàng.", font=("Segoe UI", 8), fg="#94a3b8", bg="#0c0e17", anchor="w", padx=15)
        self.lbl_status.pack(fill=tk.X, side=tk.BOTTOM)

    def browse_video(self):
        filetypes = [
            ("Video Files", "*.mp4 *.mkv *.avi *.mov *.webm *.flv *.ts *.m4v"),
            ("All Files", "*.*")
        ]
        path = filedialog.askopenfilename(title="Chọn tệp video cần xóa watermark", filetypes=filetypes)
        if not path:
            return

        self.video_path = Path(path).resolve()
        self.lbl_file.config(text=f"{self.video_path.name} ({self.video_path.stat().st_size / (1024*1024):.1f} MB)", fg="#f8fafc")
        self.extract_and_show_frame()

    def extract_and_show_frame(self):
        temp_thumb = BASE_DIR / "_temp_preview.jpg"
        cmd = [
            "ffmpeg", "-y", "-ss", "00:00:01",
            "-i", str(self.video_path),
            "-vframes", "1",
            "-q:v", "2",
            str(temp_thumb)
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True)
            if not temp_thumb.exists():
                # Try from start
                cmd[2] = "00:00:00"
                subprocess.run(cmd, capture_output=True, text=True)

            if temp_thumb.exists():
                img = Image.open(temp_thumb)
                self.orig_w, self.orig_h = img.size

                # Resize to fit canvas
                canvas_w = max(self.canvas.winfo_width(), 640)
                canvas_h = max(self.canvas.winfo_height(), 400)

                scale = min((canvas_w - 20) / self.orig_w, (canvas_h - 20) / self.orig_h, 1.0)
                new_w = int(self.orig_w * scale)
                new_h = int(self.orig_h * scale)

                self.scale_x = self.orig_w / new_w
                self.scale_y = self.orig_h / new_h

                resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                self.tk_img = ImageTk.PhotoImage(resized)

                self.canvas.delete("all")
                self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=self.tk_img, anchor=tk.CENTER)
                self.img_pos_x = (canvas_w - new_w) // 2
                self.img_pos_y = (canvas_h - new_h) // 2
                self.img_w = new_w
                self.img_h = new_h

                self.btn_process.config(state=tk.NORMAL)
                self.lbl_status.config(text=f"Đã nạp video: {self.orig_w}x{self.orig_h}. Hãy vẽ khung chữ nhật bao quanh Watermark.")
        except Exception as e:
            messagebox.showerror("Lỗi trích xuất khung hình", f"Không thể đọc khung hình video: {e}")

    def on_mouse_down(self, event):
        if not self.video_path:
            return
        self.start_x = event.x
        self.start_y = event.y
        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(self.start_x, self.start_y, self.start_x, self.start_y, 
                                                    outline="#f43f5e", width=2, fill="#f43f5e", stipple="gray25")

    def on_mouse_drag(self, event):
        if not self.start_x:
            return
        cur_x = event.x
        cur_y = event.y
        self.canvas.coords(self.rect_id, self.start_x, self.start_y, cur_x, cur_y)

    def on_mouse_up(self, event):
        if not self.start_x:
            return
        end_x = event.x
        end_y = event.y

        x1 = min(self.start_x, end_x)
        y1 = min(self.start_y, end_y)
        x2 = max(self.start_x, end_x)
        y2 = max(self.start_y, end_y)

        # Convert canvas coords to video original resolution coords
        vx1 = int(max(0, min(self.img_w, x1 - self.img_pos_x)) * self.scale_x)
        vy1 = int(max(0, min(self.img_h, y1 - self.img_pos_y)) * self.scale_y)
        vx2 = int(max(0, min(self.img_w, x2 - self.img_pos_x)) * self.scale_x)
        vy2 = int(max(0, min(self.img_h, y2 - self.img_pos_y)) * self.scale_y)

        vw = vx2 - vx1
        vh = vy2 - vy1

        if vw > 5 and vh > 5:
            self.sel_box = (vx1, vy1, vw, vh)
            self.lbl_coords.config(text=f"Vùng chọn watermark: X={vx1}, Y={vy1}, Rộng={vw}px, Cao={vh}px", fg="#10b981")
        else:
            self.sel_box = None
            self.lbl_coords.config(text="Vùng chọn quá nhỏ. Vui lòng kéo lại.", fg="#f43f5e")

    def set_preset_corner(self, corner):
        if not self.video_path or self.orig_w == 0:
            messagebox.showinfo("Chưa chọn video", "Vui lòng chọn video trước khi chọn góc.")
            return

        w = int(self.orig_w * 0.18)
        h = int(self.orig_h * 0.08)
        margin = 20

        if corner == "top-right":
            x = self.orig_w - w - margin
            y = margin
        elif corner == "top-left":
            x = margin
            y = margin
        elif corner == "bottom-right":
            x = self.orig_w - w - margin
            y = self.orig_h - h - margin
        elif corner == "bottom-left":
            x = margin
            y = self.orig_h - h - margin

        self.sel_box = (x, y, w, h)
        self.lbl_coords.config(text=f"Góc '{corner}': X={x}, Y={y}, W={w}px, H={h}px", fg="#a855f7")

        # Draw on canvas
        cx1 = self.img_pos_x + int(x / self.scale_x)
        cy1 = self.img_pos_y + int(y / self.scale_y)
        cx2 = cx1 + int(w / self.scale_x)
        cy2 = cy1 + int(h / self.scale_y)

        if self.rect_id:
            self.canvas.delete(self.rect_id)
        self.rect_id = self.canvas.create_rectangle(cx1, cy1, cx2, cy2, outline="#a855f7", width=2, fill="#a855f7", stipple="gray25")

    def start_processing(self):
        if not self.video_path:
            return

        if not self.sel_box:
            messagebox.showwarning("Chưa chọn watermark", "Vui lòng dùng chuột vẽ khung chọn Watermark hoặc bấm chọn nhanh một góc.")
            return

        self.btn_process.config(state=tk.DISABLED, text="⏳ Đang xử lý Deep Inpainting...")
        self.lbl_status.config(text="Đang xử lý mạng nơ-ron ProPainter (Trích xuất audio -> Inpainting -> Muxing)... Vui lòng đợi.")

        thread = threading.Thread(target=self.run_pipeline_worker, daemon=True)
        thread.start()

    def run_pipeline_worker(self):
        try:
            x, y, w, h = self.sel_box
            cmd = [
                sys.executable, str(CLEAN_SCRIPT),
                "--video", str(self.video_path),
                "--box", str(x), str(y), str(w), str(h)
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                output_file = self.video_path.parent / f"{self.video_path.stem}_clean{self.video_path.suffix}"
                self.after(0, lambda: self.on_success(output_file))
            else:
                self.after(0, lambda: self.on_error(res.stderr))
        except Exception as e:
            self.after(0, lambda: self.on_error(str(e)))

    def on_success(self, output_file):
        self.btn_process.config(state=tk.NORMAL, text="✨ BẮT ĐẦU XÓA WATERMARK & XUẤT FILE")
        self.lbl_status.config(text=f"Hoàn thành! Đã xuất video sạch: {output_file.name}")
        
        ans = messagebox.askyesno("Thành công!", f"Đã xóa watermark và xuất file sạch thành công:\n{output_file}\n\nBạn có muốn mở thư mục chứa video không?")
        if ans:
            subprocess.run(["explorer", f"/select,{output_file}"])

    def on_error(self, err_msg):
        self.btn_process.config(state=tk.NORMAL, text="✨ BẮT ĐẦU XÓA WATERMARK & XUẤT FILE")
        self.lbl_status.config(text="Xử lý thất bại. Xem chi tiết lỗi.")
        messagebox.showerror("Lỗi xử lý", f"ProPainter gặp lỗi:\n{err_msg[:500]}")

if __name__ == "__main__":
    app = WatermarkRemoverApp()
    app.mainloop()
