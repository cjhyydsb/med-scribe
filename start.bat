@echo off
rem ============================================================
rem  med-scribe 一键启动（Windows）
rem  从干净克隆到浏览器可用：
rem    1. 创建后端虚拟环境 backend\.venv 并安装依赖（失败自动改用清华镜像）
rem    2. 安装前端依赖（失败自动改用 npmmirror 镜像）并做首次构建自检
rem    3. 启动后端 FastAPI（http://127.0.0.1:8000）与前端 Vite（http://localhost:5173）
rem    4. 等两个服务就绪后自动打开浏览器
rem  前提：Windows 中文环境（控制台代码页 936）、Python 3.11+、Node.js 20+
rem  停止服务：关闭弹出的“med-scribe 后端 / 前端”两个命令行窗口。
rem  注：本文件为 GBK 编码，勿以 UTF-8 保存（中文会乱码）。
rem ============================================================
cd /d "%~dp0"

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

rem ---------- 后端：虚拟环境 + 依赖 ----------
if not exist backend\.venv\Scripts\python.exe (
    echo [med-scribe] 创建后端虚拟环境 backend\.venv …
    python -m venv backend\.venv
    if errorlevel 1 (
        echo [med-scribe] 创建虚拟环境失败，请确认已安装 Python 3.11+。
        pause
        exit /b 1
    )
)
set "PY=%~dp0backend\.venv\Scripts\python.exe"
echo [med-scribe] 安装/检查后端依赖…
"%PY%" -m pip install -q -r backend\requirements.txt
if errorlevel 1 (
    echo [med-scribe] 默认源安装失败，改用清华镜像重试…
    "%PY%" -m pip install -q -r backend\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
    if errorlevel 1 (
        echo [med-scribe] 后端依赖安装失败，请检查网络后重试。
        pause
        exit /b 1
    )
)

rem ---------- 前端：依赖 + 首次构建 ----------
set "FIRST_INSTALL=0"
if not exist frontend\node_modules (
    echo [med-scribe] 安装前端依赖，首次可能需要几分钟…
    pushd frontend
    call npm install
    if errorlevel 1 (
        echo [med-scribe] 默认源安装失败，改用 npmmirror 镜像重试…
        call npm install --registry=https://registry.npmmirror.com
        if errorlevel 1 (
            popd
            echo [med-scribe] 前端依赖安装失败，请检查网络后重试。
            pause
            exit /b 1
        )
    )
    popd
    set "FIRST_INSTALL=1"
)

if "%FIRST_INSTALL%"=="1" (
    echo [med-scribe] 首次构建前端，自检 TypeScript 编译与打包…
    pushd frontend
    call npm run build
    if errorlevel 1 (
        popd
        echo [med-scribe] 前端构建失败，请把上方报错反馈给维护者。
        pause
        exit /b 1
    )
    popd
)

rem ---------- 启动前后端 ----------
echo [med-scribe] 启动后端（http://127.0.0.1:8000）…
start "med-scribe 后端" cmd /k "cd /d backend && .venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000"

echo [med-scribe] 启动前端（http://localhost:5173）…
start "med-scribe 前端" cmd /k "cd /d frontend && npm run dev"

rem ---------- 等服务就绪后打开浏览器 ----------
where curl >nul 2>nul
if errorlevel 1 (
    timeout /t 8 /nobreak >nul
    goto :open_browser
)
echo [med-scribe] 等待服务就绪…
set /a WAITED=0

:check_ready
curl -s -o nul --max-time 2 http://127.0.0.1:8000/api/consultations
if errorlevel 1 goto :not_ready
curl -s -o nul --max-time 2 http://localhost:5173/
if errorlevel 1 goto :not_ready
goto :open_browser

:not_ready
set /a WAITED+=1
if %WAITED% GEQ 60 goto :open_browser
timeout /t 2 /nobreak >nul
goto :check_ready

:open_browser
echo [med-scribe] 已在浏览器打开 http://localhost:5173 ；停止服务请关闭“med-scribe 后端 / 前端”两个窗口。
start http://localhost:5173
exit /b 0
