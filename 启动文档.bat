@echo off
echo ========================================
echo 启动 Hello Transformer 文档网站
echo ========================================
echo.
echo 请在浏览器访问: http://127.0.0.1:8000
echo 按 Ctrl+C 停止服务器
echo.
cd /d "%~dp0hello-transformer"
mkdocs serve --dev-addr=127.0.0.1:8000
pause