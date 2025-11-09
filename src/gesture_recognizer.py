"""
Основной модуль для распознавания статических жестов с использованием ResNet152.
Архитектура позволяет в будущем добавить параллельное распознавание динамических жестов.
"""

import torch
import torch.nn.functional as F
from torchvision import transforms
import cv2
import numpy as np
from PIL import Image
from typing import List, Tuple, Optional, Dict
import yaml
import os

from .model_loader import load_model


class StaticGestureRecognizer:
    """
    Класс для распознавания статических жестов с использованием ResNet152.
    """
    
    def __init__(self, config_path="config.yaml", model_path=None):
        """
        Инициализация распознавателя жестов.
        
        Args:
            config_path: Путь к конфигурационному файлу
            model_path: Путь к файлу модели (если None, берется из config)
        """
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Загрузка модели
        self.model, self.device, self.classes = load_model(config_path, model_path)
        
        # Настройки инференса
        self.input_size = self.config['inference']['input_size']
        self.confidence_threshold = self.config['inference']['confidence_threshold']
        
        # Трансформации для предобработки изображения
        # ВАЖНО: Используем нормализацию HaGRID, а НЕ ImageNet!
        # Согласно оригинальному репозиторию HaGRID:
        # - LongestMaxSize до 224
        # - PadIfNeeded с value=[144,144,144]
        # - Normalize с mean=[0.54, 0.499, 0.474], std=[0.234, 0.235, 0.231]
        
        # Получаем параметры нормализации из config или используем значения HaGRID по умолчанию
        norm_config = self.config.get('normalization', {})
        mean = norm_config.get('mean', [0.54, 0.499, 0.474])
        std = norm_config.get('std', [0.234, 0.235, 0.231])
        
        print(f"✓ Используется нормализация HaGRID: mean={mean}, std={std}")
        
        # Трансформации будут применяться в preprocess_image
        # Здесь сохраняем только параметры нормализации
        self.norm_mean = mean
        self.norm_std = std
    
    def preprocess_image(self, image: np.ndarray) -> torch.Tensor:
        """
        Предобработка изображения для модели с улучшениями качества.
        
        Args:
            image: Изображение в формате BGR (OpenCV) или RGB
        
        Returns:
            Тензор готовый для передачи в модель
        """
        # Проверка типа данных и формата
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8) if image.max() <= 1.0 else image.astype(np.uint8)
        
        # Улучшение качества изображения (если включено в config)
        preprocessing = self.config.get('preprocessing', {})
        
        if preprocessing.get('crop_center', False):
            # Обрезка центральной области (фокус на руке)
            h, w = image.shape[:2]
            crop_ratio = preprocessing.get('crop_ratio', 0.7)
            crop_h = int(h * crop_ratio)
            crop_w = int(w * crop_ratio)
            start_y = (h - crop_h) // 2
            start_x = (w - crop_w) // 2
            image = image[start_y:start_y+crop_h, start_x:start_x+crop_w]
        
        # Конвертация BGR -> RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # ВАЖНО: Для Full Frame Classifier НЕ применяем улучшения контраста/яркости!
        # Модель обучалась на оригинальных изображениях, дополнительные улучшения могут ухудшить результаты
        # Оставляем только базовую конвертацию BGR -> RGB
        
        # Улучшение контраста (CLAHE) - ОТКЛЮЧЕНО по умолчанию для точности
        # if preprocessing.get('enhance_contrast', False):
        #     if len(image_rgb.shape) == 3:
        #         lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
        #         clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        #         lab[:,:,0] = clahe.apply(lab[:,:,0])
        #         image_rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        
        # Автоматическая коррекция яркости - ОТКЛЮЧЕНО по умолчанию для точности
        # if preprocessing.get('enhance_brightness', False):
        #     gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        #     mean_brightness = np.mean(gray)
        #     target_brightness = 127
        #     if mean_brightness > 0:
        #         alpha = target_brightness / mean_brightness
        #         alpha = np.clip(alpha, 0.7, 1.3)
        #         image_rgb = np.clip(image_rgb * alpha, 0, 255).astype(np.uint8)
        
        # Легкое размытие для уменьшения шума (если нужно) - ОТКЛЮЧЕНО по умолчанию
        # if preprocessing.get('gaussian_blur', False):
        #     image_rgb = cv2.GaussianBlur(image_rgb, (3, 3), 0)
        
        # Реализация LongestMaxSize + PadIfNeeded как в HaGRID
        h, w = image_rgb.shape[:2]
        max_size = self.input_size
        
        # LongestMaxSize: изменяем размер так, чтобы большая сторона стала max_size
        if max(h, w) != max_size:
            scale = max_size / max(h, w)
            new_h, new_w = int(h * scale), int(w * scale)
            image_rgb = cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # PadIfNeeded: добавляем padding до max_size x max_size со значением 144
        h, w = image_rgb.shape[:2]
        if h < max_size or w < max_size:
            # Вычисляем padding
            pad_h = max_size - h
            pad_w = max_size - w
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            
            # Получаем значение padding из config
            norm_config = self.config.get('normalization', {})
            padding_value = norm_config.get('padding_value', [144, 144, 144])
            
            # Добавляем padding
            image_rgb = cv2.copyMakeBorder(
                image_rgb, pad_top, pad_bottom, pad_left, pad_right,
                cv2.BORDER_CONSTANT, value=padding_value
            )
        
        # Конвертация в PIL Image
        pil_image = Image.fromarray(image_rgb.astype(np.uint8))
        
        # Применение трансформаций (ToTensor + Normalize)
        # Resize уже не нужен, так как мы сделали его выше
        tensor = transforms.ToTensor()(pil_image)
        norm_config = self.config.get('normalization', {})
        mean = norm_config.get('mean', [0.54, 0.499, 0.474])
        std = norm_config.get('std', [0.234, 0.235, 0.231])
        tensor = transforms.Normalize(mean=mean, std=std)(tensor)
        
        # Добавление batch dimension
        tensor = tensor.unsqueeze(0)
        
        return tensor.to(self.device)
    
    def recognize(self, image: np.ndarray, return_all: bool = False, use_tta: bool = None) -> Dict:
        """
        Распознавание жеста на изображении.
        
        Args:
            image: Изображение (BGR format от OpenCV)
            return_all: Если True, возвращает все предсказания с вероятностями
            use_tta: Использовать Test Time Augmentation (если None, берется из config)
        
        Returns:
            Словарь с результатами:
            - gesture: Название жеста (str)
            - confidence: Уверенность (float)
            - all_predictions: Все предсказания (если return_all=True)
        """
        # Определяем, использовать ли TTA
        if use_tta is None:
            use_tta = self.config['inference'].get('use_tta', False)
        
        with torch.no_grad():
            # Test Time Augmentation (TTA) для улучшения точности
            if use_tta:
                # Создаём несколько версий изображения с аугментациями
                outputs_list = []
                
                # Оригинальное изображение
                input_tensor = self.preprocess_image(image)
                outputs = self.model(input_tensor)
                outputs_list.append(outputs)
                
                # Горизонтальное отражение
                image_flipped = cv2.flip(image, 1)
                input_tensor = self.preprocess_image(image_flipped)
                outputs = self.model(input_tensor)
                outputs_list.append(outputs)
                
                # Усреднение предсказаний
                outputs = torch.stack(outputs_list).mean(dim=0)
            else:
                # Обычная обработка
                input_tensor = self.preprocess_image(image)
                outputs = self.model(input_tensor)
            
            probabilities = F.softmax(outputs, dim=1)
            
            # Получение предсказания
            confidence, predicted = torch.max(probabilities, 1)
            confidence = confidence.item()
            predicted_idx = predicted.item()
            
            # Отладочная информация (только при очень низкой уверенности и только периодически)
            # Убрали постоянный вывод для уменьшения шума в консоли
            # Раскомментируйте если нужно отладку:
            # if confidence < 0.3 and frame_count % 100 == 0:  # Только каждый 100-й кадр
            #     top5_probs, top5_idx = torch.topk(probabilities[0], min(5, len(self.classes)))
            #     print(f"\n⚠️  Низкая уверенность: {confidence:.4f}")
            #     print(f"   Топ-5 предсказаний:")
            #     for i, (prob, idx) in enumerate(zip(top5_probs, top5_idx), 1):
            #         print(f"     {i}. {self.classes[idx.item()]}: {prob.item():.4f}")
            
            # Проверка границ индекса - критически важно!
            if predicted_idx < 0 or predicted_idx >= len(self.classes):
                print(f"❌ КРИТИЧЕСКАЯ ОШИБКА: Индекс {predicted_idx} выходит за границы!")
                print(f"   Доступные индексы: 0-{len(self.classes)-1}")
                print(f"   Количество классов в модели: {len(self.classes)}")
                print(f"   Размер выходного слоя модели: {outputs.shape[1]}")
                
                # Исправляем индекс
                if predicted_idx < 0:
                    predicted_idx = 0
                else:
                    predicted_idx = len(self.classes) - 1
                
                print(f"   Исправленный индекс: {predicted_idx}")
            
            gesture_name = self.classes[predicted_idx]
            
            # Для Full Frame Classifier не используем no_gesture
            # Если уверенность низкая, возвращаем предсказание с предупреждением
            result = {
                'gesture': gesture_name,
                'confidence': confidence,
                'predicted_idx': predicted_idx,
                'low_confidence': confidence < self.confidence_threshold  # Флаг низкой уверенности
            }
            
            if return_all:
                # Все предсказания с вероятностями
                all_probs = probabilities[0].cpu().numpy()
                all_predictions = []
                
                # Проверяем границы для всех предсказаний
                max_idx = min(len(all_probs), len(self.classes))
                for idx in range(max_idx):
                    if idx < len(self.classes):
                        all_predictions.append({
                            'gesture': self.classes[idx],
                            'confidence': float(all_probs[idx])
                        })
                
                # Если модель выдала больше классов чем у нас в списке
                if len(all_probs) > len(self.classes):
                    print(f"⚠️  Предупреждение: Модель выдала {len(all_probs)} классов, но в config только {len(self.classes)}")
                    print(f"   Используются первые {len(self.classes)} классов")
                
                # Сортировка по уверенности
                all_predictions.sort(key=lambda x: x['confidence'], reverse=True)
                result['all_predictions'] = all_predictions
            
            return result
    
    def recognize_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """
        Распознавание жестов на батче изображений.
        
        Args:
            images: Список изображений
        
        Returns:
            Список результатов распознавания
        """
        results = []
        for image in images:
            result = self.recognize(image)
            results.append(result)
        return results
    
    def get_classes(self) -> List[str]:
        """Возвращает список доступных классов жестов."""
        return self.classes.copy()


class GestureRecognizerSystem:
    """
    Главный класс системы распознавания жестов.
    Поддерживает ResNet152 (HaGRID) и MediaPipe Gesture Recognizer.
    Позволяет использовать оба распознавателя параллельно или выбрать один.
    """
    
    def __init__(self, config_path="config.yaml", model_path=None):
        """
        Инициализация системы распознавания жестов.
        
        Args:
            config_path: Путь к конфигурационному файлу
            model_path: Путь к файлу модели (для ResNet152)
        """
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Определение используемых моделей
        self.use_resnet = self.config.get('models', {}).get('use_resnet', True)
        self.use_mediapipe = self.config.get('models', {}).get('use_mediapipe', False)
        
        # Инициализация распознавателя ResNet152 (HaGRID)
        self.resnet_recognizer = None
        if self.use_resnet:
            try:
                self.resnet_recognizer = StaticGestureRecognizer(config_path, model_path)
                print("✓ ResNet152 (HaGRID) инициализирован")
            except Exception as e:
                print(f"⚠️  Не удалось инициализировать ResNet152: {e}")
                self.use_resnet = False
        
        # Инициализация MediaPipe Gesture Recognizer
        self.mediapipe_recognizer = None
        if self.use_mediapipe:
            try:
                from .mediapipe_recognizer import MediaPipeGestureRecognizer
                self.mediapipe_recognizer = MediaPipeGestureRecognizer(config_path)
                print("✓ MediaPipe Gesture Recognizer инициализирован")
            except ImportError:
                print("⚠️  MediaPipe не установлен. Установите: pip install mediapipe")
                self.use_mediapipe = False
            except Exception as e:
                print(f"⚠️  Не удалось инициализировать MediaPipe: {e}")
                self.use_mediapipe = False
        
        # Инициализация распознавателя динамических жестов
        self.dynamic_enabled = self.config.get('dynamic_gestures', {}).get('enabled', False)
        self.dynamic_recognizer = None
        
        if self.dynamic_enabled:
            try:
                from .dynamic_gesture_integration import DynamicGestureRecognizer
                
                # Получаем пути к моделям из config
                dynamic_config = self.config.get('dynamic_gestures', {})
                detector_path = dynamic_config.get('detector_path', 'models/hand_detector.onnx')
                classifier_path = dynamic_config.get('classifier_path', 'models/crops_classifier.onnx')
                
                self.dynamic_recognizer = DynamicGestureRecognizer(
                    config_path=config_path,
                    detector_path=detector_path,
                    classifier_path=classifier_path
                )
                
                # Включение режима отладки если нужно
                if dynamic_config.get('debug_mode', False):
                    self.dynamic_recognizer.enable_debug(True)
                
                print("✓ Dynamic Gesture Recognizer инициализирован")
                print(f"  Поддерживаемые жесты: {len(self.dynamic_recognizer.get_supported_gestures())}")
            except ImportError as e:
                print(f"⚠️  Не удалось загрузить dynamic_gestures: {e}")
                print("   Установите репозиторий: git clone https://github.com/ai-forever/dynamic_gestures.git")
                self.dynamic_enabled = False
            except FileNotFoundError as e:
                print(f"⚠️  Модели dynamic_gestures не найдены: {e}")
                print("   Скачайте модели из репозитория dynamic_gestures")
                self.dynamic_enabled = False
            except Exception as e:
                print(f"⚠️  Ошибка инициализации dynamic_gestures: {e}")
                self.dynamic_enabled = False
        
        print("\nСистема распознавания жестов инициализирована:")
        print(f"  ResNet152 (HaGRID): {'✓ включен' if self.use_resnet else '✗ отключен'}")
        print(f"  MediaPipe: {'✓ включен' if self.use_mediapipe else '✗ отключен'}")
        print(f"  Динамические жесты: {'✓ включены' if self.dynamic_enabled and self.dynamic_recognizer else '✗ отключены'}")
    
    def recognize(self, image: np.ndarray, return_all: bool = False, use_mediapipe: bool = None) -> Dict:
        """
        Распознавание жеста на изображении.
        Может использовать ResNet152, MediaPipe или оба параллельно.
        
        Args:
            image: Изображение (BGR format)
            return_all: Если True, возвращает все предсказания
            use_mediapipe: Принудительно использовать MediaPipe (если None, берется из config)
        
        Returns:
            Словарь с результатами:
            - resnet_gesture: Результат ResNet152 (если включен)
            - mediapipe_gesture: Результат MediaPipe (если включен)
            - combined_gesture: Объединенный результат (если оба включены)
        """
        # Определяем, использовать ли MediaPipe
        if use_mediapipe is None:
            use_mediapipe = self.use_mediapipe
        
        result = {}
        
        # Распознавание через ResNet152 (HaGRID)
        if self.use_resnet and self.resnet_recognizer:
            try:
                resnet_result = self.resnet_recognizer.recognize(image, return_all)
                result['resnet_gesture'] = resnet_result
            except Exception as e:
                print(f"⚠️  Ошибка ResNet152: {e}")
                result['resnet_gesture'] = None
        
        # Распознавание через MediaPipe
        if use_mediapipe and self.mediapipe_recognizer:
            try:
                mediapipe_result = self.mediapipe_recognizer.recognize(image, return_all)
                result['mediapipe_gesture'] = mediapipe_result
            except Exception as e:
                print(f"⚠️  Ошибка MediaPipe: {e}")
                result['mediapipe_gesture'] = None
        
        # Объединение результатов если оба включены
        if self.use_resnet and use_mediapipe:
            combined_gesture = self._combine_results(result)
            result['combined_gesture'] = combined_gesture
        
        # Для обратной совместимости
        if 'resnet_gesture' in result and result['resnet_gesture']:
            result['static_gesture'] = result['resnet_gesture']
        
        # Распознавание динамических жестов (параллельно со статическими)
        if self.dynamic_enabled and self.dynamic_recognizer:
            try:
                dynamic_result = self.dynamic_recognizer.recognize(image)
                result['dynamic_gesture'] = dynamic_result
            except Exception as e:
                print(f"⚠️  Ошибка распознавания динамического жеста: {e}")
                result['dynamic_gesture'] = None
        else:
            result['dynamic_gesture'] = None
        
        return result
    
    def _combine_results(self, results: Dict) -> Dict:
        """
        Объединяет результаты от разных моделей.
        Использует результат с наибольшей уверенностью.
        
        Args:
            results: Словарь с результатами от разных моделей
        
        Returns:
            Объединенный результат
        """
        resnet = results.get('resnet_gesture')
        mediapipe = results.get('mediapipe_gesture')
        
        if not resnet and not mediapipe:
            return {'gesture': 'no_gesture', 'confidence': 0.0}
        
        if not resnet:
            return mediapipe
        if not mediapipe:
            return resnet
        
        # Выбираем результат с наибольшей уверенностью
        resnet_conf = resnet.get('confidence', 0.0)
        mediapipe_conf = mediapipe.get('confidence', 0.0)
        
        if resnet_conf >= mediapipe_conf:
            combined = resnet.copy()
            combined['source'] = 'resnet'
            combined['alternative'] = mediapipe
        else:
            combined = mediapipe.copy()
            combined['source'] = 'mediapipe'
            combined['alternative'] = resnet
        
        return combined
    
    def get_resnet_recognizer(self) -> Optional[StaticGestureRecognizer]:
        """Возвращает распознаватель ResNet152."""
        return self.resnet_recognizer
    
    def get_mediapipe_recognizer(self):
        """Возвращает распознаватель MediaPipe."""
        return self.mediapipe_recognizer
    
    def get_static_recognizer(self) -> Optional[StaticGestureRecognizer]:
        """Возвращает распознаватель статических жестов (для обратной совместимости)."""
        return self.resnet_recognizer
    
    def get_dynamic_recognizer(self):
        """Возвращает распознаватель динамических жестов."""
        return self.dynamic_recognizer
    
    def reset_dynamic_gestures(self):
        """
        Сброс состояния распознавателя динамических жестов.
        Полезно при смене сцены или начале нового сеанса.
        """
        if self.dynamic_recognizer:
            self.dynamic_recognizer.reset()


if __name__ == "__main__":
    # Тест инициализации
    recognizer = GestureRecognizerSystem()
    print("Система успешно инициализирована!")

