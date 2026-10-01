@echo off
chcp 65001 >nul
rem ============================================================
rem  med-scribe 一键启动：后端 FastAPI(8000) + 前端 Vite(5173)
rem  首次运行会自动创建后端虚拟环境并安装依赖、安装前端依赖
rem ============================================================
cd /d %~dp0

where python >nul 2>nul
if errorlevel 1 (
    echo [med-scribe] 未找到 python，请先安装 Python 3.11+ 并加入 PATH。
    pause
    exit /b 1
)
where npm >nul 2>nul
if errorlevel 1 (
    echo [med-scribe] 未找到 npm，请先安装 Node.js 20+ 并加入 PATH。
    pause
    exit /b 1
)

rem ---------- 后端依赖 ----------
if not exist backend\.venv (
    echo [med-scribe] 创建后端虚拟环境…
    python -m venv backend\.venv
    if errorlevel 1 (
        echo [med-scribe] 创建虚拟环境失败。
        pause
        exit /b 1
    )
)
echo [med-scribe] 安装/检查后端依赖…
backend\.venv\Scripts\python.exe -m pip install -q -r backend\requirements.txt
if errorlevel 1 (
    echo [med-scribe] 后端依赖安装失败，请检查网络后重试。
    pause
    exit /b 1
)

rem ---------- 前端依赖 ----------
if not exist frontend\node_modules (
    echo [med-scribe] 安装前端依赖（首次可能需要几分钟）…
    cd frontend
    call npm install
    if errorlevel 1 (
        echo [med-scribe] 前端依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
    cd ..
)

rem ---------- 启动 ----------
echo [med-scribe] 启动后端（http://127.0.0.1:8000）…
start "med-scribe 后端" cmd /k "cd /d %~dp0backend && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo [med-scribe] 启动前端（http://localhost:5173）…
start "med-scribe 前端" cmd /k "cd /d %~dp0frontend && npm run dev"

timeout /t 5 /nobreak >nul
echo [med-scribe] 已在浏览器打开 http://localhost:5173 ，关闭对应窗口即可停止服务。
start http://localhost:5173
