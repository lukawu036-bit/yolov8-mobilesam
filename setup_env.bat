@echo off
echo 正在创建虚拟环境...
python -m venv venv

echo.
echo 虚拟环境创建完成！
echo.
echo 请使用以下命令激活虚拟环境：
echo   venv\Scripts\activate
echo.
echo 然后安装依赖：
echo   pip install -r requirements.txt
echo.

pause

