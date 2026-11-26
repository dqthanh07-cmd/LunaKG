@echo off
chcp 65001 > nul
title ProPainter Video Watermark Remover

echo ========================================================
echo     PROPAINTER VIDEO WATERMARK REMOVER - AI INPAINTING
echo ========================================================
echo.

python gui_remover.py
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Có lỗi xảy ra khi khởi động. Đang kiểm tra môi trường...
    python setup_propainter.py
    pause
)
