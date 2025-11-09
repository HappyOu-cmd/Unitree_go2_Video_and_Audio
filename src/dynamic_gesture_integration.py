"""
Интеграция для распознавания динамических жестов из репозитория ai-forever/dynamic_gestures.
Это обертка для интеграции в нашу систему распознавания жестов.
"""

import sys
import os
from typing import Dict, List, Optional, Deque
from collections import deque
import numpy as np
import cv2

# Попытка импорта модулей из dynamic_gestures
try:
    # Проверяем, установлен ли репозиторий dynamic_gestures
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'dynamic_gestures'))
    
    try:
        from main_controller import MainController
        from utils.enums import DynamicGesture, Action
        DYNAMIC_GESTURES_AVAILABLE = True
        print("✓ Модули dynamic_gestures найдены")
    except ImportError:
        # Пробуем альтернативный путь
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
        try:
            from dynamic_gestures.main_controller import MainController
            from dynamic_gestures.utils.enums import DynamicGesture, Action
            DYNAMIC_GESTURES_AVAILABLE = True
            print("✓ Модули dynamic_gestures найдены (альтернативный путь)")
        except ImportError:
            DYNAMIC_GESTURES_AVAILABLE = False
            print("⚠️  Репозиторий dynamic_gestures не найден")
            print("   Клонируйте репозиторий: git clone https://github.com/ai-forever/dynamic_gestures.git")
            print("   Или установите зависимости согласно документации")
except Exception as e:
    DYNAMIC_GESTURES_AVAILABLE = False
    print(f"⚠️  Ошибка при загрузке dynamic_gestures: {e}")


class DynamicGestureRecognizer:
    """
    Обертка для распознавания динамических жестов из репозитория ai-forever/dynamic_gestures.
    """
    
    def __init__(self, config_path="config.yaml", detector_path=None, classifier_path=None):
        """
        Инициализация распознавателя динамических жестов.
        
        Args:
            config_path: Путь к конфигурационному файлу
            detector_path: Путь к модели детектора рук (hand_detector.onnx)
            classifier_path: Путь к модели классификатора жестов (crops_classifier.onnx)
        """
        if not DYNAMIC_GESTURES_AVAILABLE:
            raise ImportError(
                "Модули dynamic_gestures не найдены. "
                "Установите репозиторий: git clone https://github.com/ai-forever/dynamic_gestures.git"
            )
        
        import yaml
        
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Настройки динамических жестов
        dynamic_config = self.config.get('dynamic_gestures', {})
        self.frame_buffer_size = dynamic_config.get('frame_buffer_size', 30)
        self.enabled = dynamic_config.get('enabled', False)
        
        # Пути к моделям
        if detector_path is None:
            detector_path = dynamic_config.get('detector_path', 'models/hand_detector.onnx')
        if classifier_path is None:
            classifier_path = dynamic_config.get('classifier_path', 'models/crops_classifier.onnx')
        
        # Проверка существования моделей
        if not os.path.exists(detector_path):
            raise FileNotFoundError(
                f"Модель детектора не найдена: {detector_path}\n"
                f"Скачайте модель из репозитория dynamic_gestures"
            )
        if not os.path.exists(classifier_path):
            raise FileNotFoundError(
                f"Модель классификатора не найдена: {classifier_path}\n"
                f"Скачайте модель из репозитория dynamic_gestures"
            )
        
        # Инициализация MainController из dynamic_gestures
        try:
            self.controller = MainController(
                detector_path=detector_path,
                classifier_path=classifier_path,
                debug=False  # Можно включить для отладки
            )
            print(f"✓ Dynamic Gesture Recognizer инициализирован")
            print(f"  Детектор: {detector_path}")
            print(f"  Классификатор: {classifier_path}")
        except Exception as e:
            print(f"✗ Ошибка инициализации MainController: {e}")
            raise
    
    def recognize(self, image: np.ndarray) -> Optional[Dict]:
        """
        Распознавание динамического жеста на изображении.
        Требует последовательность кадров (frame buffer) для работы.
        
        Args:
            image: Изображение (BGR format)
        
        Returns:
            Словарь с результатом динамического жеста или None
        """
        if not self.enabled:
            return None
        
        try:
            # MainController обрабатывает кадр и возвращает результат
            # Он сам управляет внутренним буфером кадров
            result = self.controller.process_frame(image)
            
            if result:
                # Преобразуем результат в наш формат
                dynamic_result = {
                    'gesture': result.get('gesture', None),
                    'action': result.get('action', None),
                    'confidence': result.get('confidence', 0.0),
                    'hand_tracked': result.get('hand_tracked', False)
                }
                return dynamic_result
        except Exception as e:
            print(f"⚠️  Ошибка распознавания динамического жеста: {e}")
        
        return None
    
    def get_supported_gestures(self) -> List[str]:
        """
        Возвращает список поддерживаемых динамических жестов.
        """
        if not DYNAMIC_GESTURES_AVAILABLE:
            return []
        
        try:
            # Получаем список из enums
            gestures = [gesture.name for gesture in DynamicGesture]
            return gestures
        except:
            # Возвращаем базовый список если не удалось получить
            return [
                'ZOOM_IN_OUT', 'ZOOM',
                'DRAG_AND_DROP',
                'SWIPE_UP', 'SWIPE_DOWN', 'SWIPE_LEFT', 'SWIPE_RIGHT',
                'SWIPE2_UP', 'SWIPE2_DOWN', 'SWIPE2_LEFT', 'SWIPE2_RIGHT',
                'SWIPE3_UP', 'SWIPE3_DOWN', 'SWIPE3_LEFT', 'SWIPE3_RIGHT',
                'FAST_SWIPE_UP', 'FAST_SWIPE_DOWN',
                'CLICK'
            ]
    
    def reset(self):
        """
        Сброс внутреннего состояния (буфер кадров и трекеры).
        """
        if hasattr(self, 'controller'):
            # MainController может иметь метод reset
            if hasattr(self.controller, 'reset'):
                self.controller.reset()
    
    def enable_debug(self, enabled: bool = True):
        """
        Включение/выключение режима отладки.
        
        Args:
            enabled: Включить отладку
        """
        if hasattr(self, 'controller'):
            if hasattr(self.controller, 'set_debug'):
                self.controller.set_debug(enabled)
            elif hasattr(self.controller, 'debug'):
                self.controller.debug = enabled


