#!/bin/bash
# Скрипт быстрой установки проекта на Ubuntu
# Использование: chmod +x setup_ubuntu.sh && ./setup_ubuntu.sh

set -e  # Остановка при ошибке

echo "=========================================="
echo "Установка CameraHaGrid на Ubuntu"
echo "=========================================="

# Проверка на root
if [ "$EUID" -eq 0 ]; then 
   echo "⚠️  Не запускайте скрипт от root. Используйте обычного пользователя."
   exit 1
fi

# Обновление системы
echo ""
echo "📦 Обновление системы..."
sudo apt update && sudo apt upgrade -y

# Установка Python и зависимостей
echo ""
echo "🐍 Установка Python и системных зависимостей..."
sudo apt install -y \
    python3 \
    python3-pip \
    python3-venv \
    libopencv-dev \
    python3-opencv \
    v4l-utils \
    libgl1-mesa-glx \
    libglib2.0-0

# Создание виртуального окружения
echo ""
echo "📁 Создание виртуального окружения..."
if [ -d "venv" ]; then
    echo "⚠️  Папка venv уже существует. Пропускаем создание."
else
    python3 -m venv venv
    echo "✓ Виртуальное окружение создано"
fi

# Активация и установка зависимостей
echo ""
echo "📚 Установка Python пакетов..."
source venv/bin/activate

# Обновление pip
pip install --upgrade pip

# Проверка наличия requirements.txt
if [ ! -f "requirements.txt" ]; then
    echo "❌ Файл requirements.txt не найден!"
    exit 1
fi

# Установка зависимостей
pip install -r requirements.txt

# Проверка наличия PyTorch и установка с CUDA если нужно
echo ""
echo "🔍 Проверка PyTorch..."
if ! python -c "import torch" 2>/dev/null; then
    echo "⚠️  PyTorch не установлен. Установка..."
    
    # Проверка наличия NVIDIA GPU
    if command -v nvidia-smi &> /dev/null; then
        echo "✓ NVIDIA GPU обнаружена. Установка PyTorch с CUDA..."
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
    else
        echo "✓ Установка PyTorch для CPU..."
        pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    fi
fi

# Добавление пользователя в группу video (для доступа к камере)
echo ""
echo "📹 Настройка доступа к камере..."
if ! groups $USER | grep -q video; then
    sudo usermod -a -G video $USER
    echo "✓ Пользователь добавлен в группу video"
    echo "⚠️  Для применения изменений перезайдите в систему!"
else
    echo "✓ Пользователь уже в группе video"
fi

# Проверка модели
echo ""
echo "🤖 Проверка модели..."
if [ ! -f "models/ResNet152.pth" ]; then
    echo "⚠️  Модель ResNet152.pth не найдена в models/"
    echo "   Скачайте модель и поместите в models/ResNet152.pth"
else
    MODEL_SIZE=$(du -h models/ResNet152.pth | cut -f1)
    echo "✓ Модель найдена (размер: $MODEL_SIZE)"
fi

# Финальная проверка
echo ""
echo "=========================================="
echo "✅ Установка завершена!"
echo "=========================================="
echo ""
echo "Следующие шаги:"
echo "1. Если вы были добавлены в группу video - перезайдите в систему"
echo "2. Активируйте виртуальное окружение:"
echo "   source venv/bin/activate"
echo "3. Проверьте камеру:"
echo "   v4l2-ctl --list-devices"
echo "4. Запустите проект:"
echo "   python demo_camera.py"
echo ""
echo "Для проверки CUDA (если есть GPU):"
echo "   python -c \"import torch; print('CUDA:', torch.cuda.is_available())\""
echo ""


