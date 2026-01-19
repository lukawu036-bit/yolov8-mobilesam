# YOLOv8 和 MobileSAM 虚拟环境设置脚本

Write-Host "正在检查 Python 安装..." -ForegroundColor Cyan

# 检查 Python 是否安装
try {
    $pythonVersion = python --version 2>&1
    Write-Host "找到 Python: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "错误: 未找到 Python！" -ForegroundColor Red
    Write-Host "请先安装 Python 3.8 或更高版本" -ForegroundColor Yellow
    Write-Host "下载地址: https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}

Write-Host "`n正在创建虚拟环境..." -ForegroundColor Cyan
python -m venv venv

if ($LASTEXITCODE -eq 0) {
    Write-Host "虚拟环境创建成功！" -ForegroundColor Green
    
    Write-Host "`n正在激活虚拟环境..." -ForegroundColor Cyan
    & .\venv\Scripts\Activate.ps1
    
    Write-Host "`n正在升级 pip..." -ForegroundColor Cyan
    python -m pip install --upgrade pip
    
    Write-Host "`n正在安装依赖包..." -ForegroundColor Cyan
    pip install -r requirements.txt
    
    Write-Host "`n========================================" -ForegroundColor Green
    Write-Host "环境设置完成！" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "`n注意: MobileSAM 需要额外安装，请运行：" -ForegroundColor Yellow
    Write-Host "  pip install git+https://github.com/ChaoningZhang/MobileSAM.git" -ForegroundColor Yellow
    Write-Host "`n或者克隆仓库后安装：" -ForegroundColor Yellow
    Write-Host "  git clone https://github.com/ChaoningZhang/MobileSAM.git" -ForegroundColor Yellow
    Write-Host "  cd MobileSAM" -ForegroundColor Yellow
    Write-Host "  pip install -e ." -ForegroundColor Yellow
} else {
    Write-Host "虚拟环境创建失败！" -ForegroundColor Red
    exit 1
}

