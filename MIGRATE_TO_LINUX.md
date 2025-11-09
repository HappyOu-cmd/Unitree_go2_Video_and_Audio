# Руководство по переносу проекта на Linux (Ubuntu)

## 📋 Содержание

1. [Что нужно перенести](#что-нужно-перенести)
2. [Подготовка к переносу](#подготовка-к-переносу)
3. [Установка на Ubuntu](#установка-на-ubuntu)
4. [Особенности Linux](#особенности-linux)
5. [Возможные проблемы](#возможные-проблемы)

---

## Что нужно перенести

### ✅ Обязательно перенести:

1. **Исходный код:**
   - `src/` - все модули проекта
   - `demo_camera.py` - основной скрипт
   - `config.yaml` - конфигурация
   - `requirements.txt` - зависимости

2. **Модели:**
   - `models/ResNet152.pth` - модель ResNet152 (если есть)
   - `models/hand_detector.onnx` - для динамических жестов (если используется)
   - `models/crops_classifier.onnx` - для динамических жестов (если используется)

3. **Конфигурация:**
   - `config.yaml` - файл конфигурации (проверьте пути к моделям)

### 📝 Можно не переносить:

- Скриншоты (`screenshot_*.jpg`)
- Временные файлы
- `__pycache__/` папки
- `.pyc` файлы

---

## Подготовка к переносу

### 1. Создайте архив проекта на Windows

```powershell
# В PowerShell, в папке проекта
# Исключите ненужные файлы
Compress-Archive -Path src, demo_camera.py, config.yaml, requirements.txt, models -DestinationPath CameraHaGrid.zip
```

Или вручную:
- Скопируйте папку проекта
- Удалите `__pycache__`, `*.pyc`, скриншоты
- Создайте ZIP архив

### 2. Альтернативно: используйте Git

```bash
# На Windows
git init
git add .
git commit -m "Initial commit"
# Загрузите в GitHub/GitLab или перенесите .git папку
```

---

## Установка на Ubuntu

### 1. Перенесите файлы

```bash
# Распакуйте архив или клонируйте из Git
cd ~/Projects  # или любая удобная папка
unzip CameraHaGrid.zip
cd CameraHaGrid

# Или через Git:
git clone <ваш-репозиторий>
cd CameraHaGrid
```

### 2. Установите Python 3.9+ и зависимости системы

```bash
# Обновление системы
sudo apt update && sudo apt upgrade -y

# Установка Python и pip
sudo apt install python3 python3-pip python3-venv -y

# Установка системных зависимостей для OpenCV
sudo apt install libopencv-dev python3-opencv -y

# Для работы с камерой (V4L2)
sudo apt install v4l-utils -y

# Дополнительные библиотеки (если нужно)
sudo apt install libgl1-mesa-glx libglib2.0-0 -y
```

### 3. Создайте виртуальное окружение

```bash
# Создайте виртуальное окружение
python3 -m venv venv

# Активируйте его
source venv/bin/activate
```

### 4. Установите Python зависимости

```bash
# Обновление pip
pip install --upgrade pip

# Установка зависимостей
pip install -r requirements.txt
```

**Примечание:** PyTorch для Linux может потребовать отдельной установки с CUDA:

```bash
# Для CPU версии:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Для CUDA (если есть NVIDIA GPU):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Проверьте [PyTorch официальный сайт](https://pytorch.org/) для актуальных команд.

### 5. Настройте конфигурацию

Проверьте `config.yaml`:

```yaml
camera:
  source: 0  # На Linux обычно 0 для встроенной камеры
  # или путь: /dev/video0, /dev/video1 и т.д.
  
model:
  path: "models/ResNet152.pth"  # Проверьте, что путь правильный
```

### 6. Проверьте камеру

```bash
# Список доступных камер
v4l2-ctl --list-devices

# Или через Python
python3 -c "import cv2; print([i for i in range(10) if cv2.VideoCapture(i).isOpened()])"
```

### 7. Запустите проект

```bash
# Убедитесь, что виртуальное окружение активно
source venv/bin/activate

# Запуск
python demo_camera.py
```

---

## Особенности Linux

### Пути к камере

На Linux камеры обычно доступны как:
- `/dev/video0` - первая камера
- `/dev/video1` - вторая камера
- Или через индекс: `0`, `1`, `2` и т.д.

В `config.yaml` можно использовать:

```yaml
camera:
  source: 0  # Индекс (рекомендуется)
  # или
  # source: "/dev/video0"  # Путь к устройству
```

### Разрешения на камеру

Если камера не открывается:

```bash
# Добавьте пользователя в группу video
sudo usermod -a -G video $USER

# Перезайдите в систему для применения изменений
```

Или используйте с `sudo` (не рекомендуется):
```bash
sudo python demo_camera.py
```

### CUDA на Linux

Если используете GPU с CUDA:

1. **Установите NVIDIA драйверы:**
```bash
sudo ubuntu-drivers autoinstall
# Или выберите версию вручную
sudo apt install nvidia-driver-535  # проверьте актуальную версию
```

2. **Установите CUDA Toolkit** (опционально, PyTorch поставляется с CUDA):
```bash
# Обычно не требуется, PyTorch включает CUDA
```

3. **Проверьте CUDA:**
```bash
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

### Разрешения файлов

Убедитесь, что файлы имеют правильные разрешения:

```bash
# Дайте права на выполнение (если нужно)
chmod +x demo_camera.py

# Убедитесь, что папка models доступна для чтения
chmod -R 755 models/
```

---

## Возможные проблемы

### Проблема 1: Камера не открывается

**Решение:**
```bash
# Проверьте доступные камеры
ls -l /dev/video*

# Проверьте разрешения
groups $USER

# Добавьте в группу video
sudo usermod -a -G video $USER
# Перезайдите в систему
```

### Проблема 2: OpenCV не находит камеру

**Решение:**
```bash
# Установите V4L2 утилиты
sudo apt install v4l-utils -y

# Проверьте камеру
v4l2-ctl --list-devices
```

### Проблема 3: Ошибки с путями (Windows vs Linux)

**Решение:**
- Используйте относительные пути: `models/ResNet152.pth`
- Или используйте `os.path.join()` в коде
- Проверьте, что все пути используют `/` вместо `\`

### Проблема 4: PyTorch не видит GPU

**Решение:**
```bash
# Проверьте драйверы NVIDIA
nvidia-smi

# Проверьте PyTorch с CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Проверьте в Python
python3 -c "import torch; print(torch.cuda.is_available())"
```

### Проблема 5: MediaPipe не работает

**Решение:**
```bash
# Установите дополнительные зависимости
sudo apt install libgstreamer1.0-0 gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-plugins-bad gstreamer1.0-plugins-ugly -y

# Переустановите MediaPipe
pip uninstall mediapipe
pip install mediapipe
```

### Проблема 6: Отображение OpenCV (GUI)

Если окно не открывается (на сервере без дисплея):

```bash
# Установите X11 forwarding (для SSH)
# Или используйте VNC
# Или запустите на локальной машине с дисплеем
```

Для бездисплейной системы можно использовать сохранение скриншотов вместо `cv2.imshow()`.

---

## Быстрая установка через скрипт

Используйте готовый скрипт `setup_ubuntu.sh`:

```bash
# Сделайте исполняемым
chmod +x setup_ubuntu.sh

# Запустите
./setup_ubuntu.sh
```

Скрипт автоматически:
- Обновит систему
- Установит все зависимости
- Создаст виртуальное окружение
- Установит Python пакеты
- Настроит доступ к камере
- Проверит наличие модели

**После установки:**
```bash
# Активируйте виртуальное окружение
source venv/bin/activate

# Запустите проект
python demo_camera.py
```

---

## Проверка после установки

```bash
# 1. Проверьте Python
python3 --version  # Должно быть 3.9+

# 2. Проверьте виртуальное окружение
source venv/bin/activate
which python  # Должно показать путь к venv

# 3. Проверьте зависимости
pip list | grep -E "(torch|opencv|mediapipe)"

# 4. Проверьте камеру
python3 -c "import cv2; cap = cv2.VideoCapture(0); print('Camera OK:', cap.isOpened()); cap.release()"

# 5. Проверьте модель (если есть)
ls -lh models/ResNet152.pth

# 6. Запустите проект
python demo_camera.py
```

---

## Дополнительные советы

### 1. Используйте Git для версионирования

```bash
# На Windows (перед переносом)
git init
git add .
git commit -m "Windows version"

# На Linux
git clone <репозиторий> или просто скопируйте .git
```

### 2. Настройте IDE на Linux

- **PyCharm:** Просто откройте папку проекта
- **VSCode:** Установите расширение Python
- **Vim/Neovim:** Используйте coc-pyright или LSP

### 3. Оптимизация производительности

```bash
# Установите CUDA версию PyTorch для GPU
# Используйте меньшее разрешение камеры в config.yaml
# Настройте process_every_n_frames для снижения нагрузки
```

---

## Сравнение Windows vs Linux

| Аспект | Windows | Linux |
|--------|---------|-------|
| Путь к камере | `0`, `1`, URL | `/dev/video0`, `0`, `1` |
| Разделитель пути | `\` | `/` |
| CUDA | Нужны драйверы + PyTorch | Драйверы + PyTorch |
| Разрешения | Обычно не требуются | Нужны для камеры |
| Виртуальное окружение | `venv\Scripts\activate` | `source venv/bin/activate` |
| Установка OpenCV | `pip install opencv-python` | `apt install python3-opencv` + `pip` |

---

## Контакты и помощь

Если возникнут проблемы:
1. Проверьте логи ошибок
2. Проверьте версии зависимостей
3. Убедитесь, что все пути правильные
4. Проверьте разрешения файлов и устройств

Удачи с переносом на Ubuntu! 🐧

