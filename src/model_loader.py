"""
Модуль для загрузки и инициализации модели ResNet152 для распознавания жестов.
"""

import torch
import torch.nn as nn
from torchvision import models
import yaml
import os


class GestureResNet152(nn.Module):
    """
    Обертка для ResNet152, адаптированная для распознавания жестов HaGRID.
    """
    def __init__(self, num_classes=33):
        """
        Инициализация модели для Full Frame Classifier.
        
        Args:
            num_classes: Количество классов жестов (33 для Full Frame, без no_gesture)
        """
        super(GestureResNet152, self).__init__()
        
        # НЕ загружаем веса ImageNet - будем загружать только предобученные веса HaGRID
        # Создаем ResNet152 с нуля для точного соответствия архитектуре из checkpoint
        resnet = models.resnet152(weights=None)  # Без ImageNet весов
        
        # Заменяем последний слой для нашего количества классов
        num_features = resnet.fc.in_features
        resnet.fc = nn.Linear(num_features, num_classes)
        
        self.model = resnet
    
    def forward(self, x):
        return self.model(x)


def load_model(config_path="config.yaml", model_path=None):
    """
    Загружает предобученную модель ResNet152 для распознавания жестов.
    
    Args:
        config_path: Путь к конфигурационному файлу
        model_path: Путь к файлу модели (если None, берется из config)
    
    Returns:
        model: Загруженная модель
        device: Устройство для вычислений (cuda/cpu)
        classes: Список классов жестов
    """
    # Загрузка конфигурации
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    device = config['model']['device']
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA недоступна, используется CPU")
        device = "cpu"
    
    device = torch.device(device)
    
    # Количество классов
    num_classes = config['model']['num_classes']
    
    # Путь к модели
    if model_path is None:
        model_path = config['model']['path']
    
    # Проверяем имя модели из конфига
    model_name_from_config = config['model'].get('name', 'ResNet152')
    
    # Нормализация пути (работает с относительными и абсолютными путями)
    if not os.path.isabs(model_path):
        # Если путь относительный, проверяем от корня проекта
        if config_path != "config.yaml" and os.path.exists(config_path):
            base_dir = os.path.dirname(os.path.abspath(config_path))
        else:
            base_dir = os.getcwd()
        
        # Проверяем существование файла относительно base_dir
        full_path = os.path.join(base_dir, model_path)
        if os.path.exists(full_path):
            model_path = os.path.normpath(full_path)
        else:
            # Если не найден, пробуем от текущей директории
            if os.path.exists(model_path):
                model_path = os.path.normpath(os.path.abspath(model_path))
            else:
                model_path = os.path.normpath(os.path.join(base_dir, model_path))
    
    # Загрузка весов для ResNet152
    if not os.path.exists(model_path):
        print(f"Ошибка: Файл модели ResNet152.pth не найден: {model_path}")
        print("Пожалуйста, скачайте модель ResNet152.pth и поместите в папку models/")
        print("Ссылка: https://rndml-team-cv.obs.ru-moscow-1.hc.sbercloud.ru/datasets/hagrid_v2/models/ResNet152.pth")
        print("Или используйте: python download_model.py")
        raise FileNotFoundError(f"Модель ResNet152.pth не найдена: {model_path}")
    
    print(f"Загрузка модели ResNet152 из {model_path}...")
    file_size = os.path.getsize(model_path) / (1024 * 1024)  # Размер в MB
    print(f"Размер файла: {file_size:.2f} MB")
    
    checkpoint = torch.load(model_path, map_location=device)
    
    # Получаем state_dict из checkpoint (специфично для HaGRID checkpoint)
    state_dict = None
    checkpoint_num_classes = None
    
    if isinstance(checkpoint, dict):
        if 'MODEL_STATE' in checkpoint:
            # Формат checkpoint с метаданными из HaGRID
            state_dict = checkpoint['MODEL_STATE']
            print("Найден формат checkpoint с MODEL_STATE")
            # Проверяем метаданные
            if 'num_classes' in checkpoint:
                checkpoint_num_classes = checkpoint['num_classes']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Пробуем использовать весь словарь как state_dict
            state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # Определяем количество классов из state_dict (проверяем последний слой fc)
    if state_dict is not None:
        # Ищем ключ с fc.weight для определения количества классов
        fc_weight_key = None
        for key in ['fc.weight', 'model.fc.weight']:
            if key in state_dict:
                fc_weight_key = key
                break
        
        if fc_weight_key is None:
            # Пробуем найти любой ключ с 'fc.weight'
            for key in state_dict.keys():
                if 'fc.weight' in key or key.endswith('fc.weight'):
                    fc_weight_key = key
                    break
        
        if fc_weight_key:
            checkpoint_num_classes = state_dict[fc_weight_key].shape[0]
            print(f"✓ Определено количество классов из checkpoint: {checkpoint_num_classes}")
            if checkpoint_num_classes == 33:
                print("  Режим: Full Frame Classifier (33 класса, без no_gesture)")
            elif checkpoint_num_classes == 34:
                print("  Режим: Детектор (34 класса, с no_gesture)")
        
        # Используем количество классов из checkpoint, если определено
        if checkpoint_num_classes is not None:
            if checkpoint_num_classes != num_classes:
                print(f"\n⚠️  Конфликт: checkpoint имеет {checkpoint_num_classes} классов, config - {num_classes}")
                print(f"  Используется количество классов из checkpoint: {checkpoint_num_classes}")
                if checkpoint_num_classes == 34 and num_classes == 33:
                    print("\n  ⚠️  ВНИМАНИЕ: Модель-детектор (34 класса), но config настроен на Full Frame (33 класса)")
                    print("     Измените config.yaml: num_classes: 34 для использования детектора")
                    print("     Или используйте модель Full Frame Classifier (33 класса)")
            num_classes = checkpoint_num_classes
    
    # Создание модели ResNet152 с правильным количеством классов
    model = GestureResNet152(num_classes=num_classes)
    
    # Загрузка весов в модель
    if state_dict is None:
        print("Ошибка: Не удалось извлечь state_dict из checkpoint ResNet152")
        raise ValueError("Не удалось загрузить веса модели из checkpoint")
    
    # Получаем ключи модели и checkpoint для ResNet152
    model_keys = set(model.state_dict().keys())
    checkpoint_keys = set(state_dict.keys())
    
    # Обработка префиксов для HaGRID checkpoint
    # Проверяем совпадение ключей и корректируем префиксы при необходимости
    print(f"Диагностика ключей:")
    print(f"  Checkpoint (первые 3): {list(checkpoint_keys)[:3]}")
    print(f"  Модель (первые 3): {list(model_keys)[:3]}")
    
    # Проверяем прямое совпадение
    direct_match = {k: v for k, v in state_dict.items() if k in model_keys}
    
    if len(direct_match) < len(model_keys) // 2:
        # Нет прямого совпадения, пробуем добавить префикс 'model.'
        new_state_dict = {}
        for k, v in state_dict.items():
            new_key = 'model.' + k
            if new_key in model_keys:
                new_state_dict[new_key] = v
            elif k in model_keys:
                new_state_dict[k] = v
        
        if len(new_state_dict) > len(direct_match):
            state_dict = new_state_dict
            print(f"✓ Префикс 'model.' добавлен - сопоставлено {len(state_dict)} ключей")
        else:
            # Пробуем убрать префикс если он есть
            new_state_dict_no_prefix = {}
            for k, v in state_dict.items():
                if k.startswith('model.'):
                    new_key = k[6:]
                    if new_key in model_keys:
                        new_state_dict_no_prefix[new_key] = v
                elif k in model_keys:
                    new_state_dict_no_prefix[k] = v
            
            if len(new_state_dict_no_prefix) > len(new_state_dict):
                state_dict = new_state_dict_no_prefix
                print(f"✓ Префикс 'model.' удалён - сопоставлено {len(state_dict)} ключей")
            elif new_state_dict:
                state_dict = new_state_dict
                print(f"⚠ Частичное сопоставление - найдено {len(state_dict)} ключей")
    else:
        print(f"✓ Прямое сопоставление - найдено {len(direct_match)} ключей")
    
    # Загрузка весов в модель ResNet152
    try:
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        
        if missing_keys:
            print(f"\nПредупреждение: {len(missing_keys)} слоёв не найдены в checkpoint")
            # Показываем только первые 10 для краткости
            for key in missing_keys[:10]:
                print(f"  - {key}")
            if len(missing_keys) > 10:
                print(f"  ... и еще {len(missing_keys) - 10} слоёв")
        
        if unexpected_keys:
            print(f"\nИнформация: {len(unexpected_keys)} ключей не используются:")
            for key in unexpected_keys[:5]:
                print(f"  - {key}")
            if len(unexpected_keys) > 5:
                print(f"  ... и еще {len(unexpected_keys) - 5} ключей")
        
        loaded_count = len(model.state_dict()) - len(missing_keys)
        if not missing_keys:
            print(f"✓ Модель ResNet152 успешно загружена из {model_path}")
        else:
            print(f"✓ Модель ResNet152 частично загружена: {loaded_count}/{len(model.state_dict())} слоёв")
            
    except Exception as e:
        print(f"✗ Ошибка при загрузке весов ResNet152: {e}")
        import traceback
        traceback.print_exc()
        raise ValueError(f"Не удалось загрузить веса модели ResNet152 из {model_path}")
    
    # Перевод модели в режим оценки
    model.eval()
    model.to(device)
    
    # Список классов из конфига
    classes = config['classes']
    
    # Проверка соответствия количества классов модели
    if hasattr(model.model, 'fc'):
        model_num_classes = model.model.fc.out_features
        config_num_classes = len(classes)
        
        if model_num_classes != config_num_classes:
            print(f"\n⚠️  Несоответствие количества классов!")
            print(f"  Модель имеет: {model_num_classes} классов")
            print(f"  Конфигурация содержит: {config_num_classes} классов")
            
            if model_num_classes == 34 and config_num_classes == 33:
                print(f"\n⚠️  ВНИМАНИЕ: Модель-детектор (34 класса), но config настроен на Full Frame (33 класса)")
                print(f"     Добавляем 'no_gesture' к списку классов для совместимости")
                if 'no_gesture' not in classes:
                    classes = classes + ['no_gesture']
                    print(f"     ✓ Список классов обновлён: теперь {len(classes)} классов")
            elif model_num_classes == 33 and config_num_classes == 34:
                print(f"\n✓ Модель Full Frame Classifier (33 класса)")
                print(f"     Удаляем 'no_gesture' из списка классов")
                if 'no_gesture' in classes:
                    classes = [c for c in classes if c != 'no_gesture']
                    print(f"     ✓ Список классов обновлён: теперь {len(classes)} классов (Full Frame режим)")
            elif model_num_classes > config_num_classes:
                print(f"  ⚠️  Модель имеет больше классов - будут использованы первые {config_num_classes}")
                print(f"     Недостающие классы будут недоступны")
            else:
                print(f"  ⚠️  Модель имеет меньше классов - некоторые классы будут недоступны")
                classes = classes[:model_num_classes]
                print(f"     Список классов обрезан до {len(classes)}")
        else:
            if model_num_classes == 33:
                print(f"✓ Количество классов совпадает: {model_num_classes} (Full Frame Classifier режим)")
            elif model_num_classes == 34:
                print(f"✓ Количество классов совпадает: {model_num_classes} (Детектор режим)")
    
    return model, device, classes


if __name__ == "__main__":
    # Тест загрузки модели
    model, device, classes = load_model()
    print(f"Модель загружена на устройство: {device}")
    print(f"Количество классов: {len(classes)}")
    print(f"Классы: {classes}")

