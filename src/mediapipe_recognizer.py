"""
Модуль для распознавания жестов с использованием MediaPipe Tasks Gesture Recognizer.
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import yaml

try:
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    from mediapipe import solutions
    from mediapipe.framework.formats import landmark_pb2
    import mediapipe as mp
    import os
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    import os  # Для работы без MediaPipe


class MediaPipeGestureRecognizer:
    """
    Класс для распознавания жестов с использованием MediaPipe Tasks Gesture Recognizer.
    """
    
    # Маппинг жестов MediaPipe на стандартные названия
    GESTURE_MAPPING = {
        'None': 'no_gesture',
        'Thumb_Up': 'like',
        'Thumb_Down': 'dislike',
        'Open_Palm': 'palm',
        'Closed_Fist': 'fist',
        'Pointing_Up': 'one',
        'Victory': 'peace',
        'ILoveYou': 'hand_heart',
        'Thumb_Up_Left': 'like',
        'Thumb_Up_Right': 'like',
        'Thumb_Down_Left': 'dislike',
        'Thumb_Down_Right': 'dislike',
        'Call_Me': 'call',
        'Finger_Snap': 'ok',
        'Middle_Finger': None,  # Исключаем нецензурные жесты
        'Finger_Splayed': 'palm',
    }
    
    def __init__(self, config_path="config.yaml"):
        """
        Инициализация MediaPipe Gesture Recognizer.
        
        Args:
            config_path: Путь к конфигурационному файлу
        """
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("MediaPipe не установлен. Установите: pip install mediapipe")
        
        # Загрузка конфигурации
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # Настройки MediaPipe
        self.confidence_threshold = self.config.get('mediapipe', {}).get('confidence_threshold', 0.5)
        self.num_hands = self.config.get('mediapipe', {}).get('num_hands', 2)
        self.min_hand_detection_confidence = self.config.get('mediapipe', {}).get('min_hand_detection_confidence', 0.5)
        self.min_hand_presence_confidence = self.config.get('mediapipe', {}).get('min_hand_presence_confidence', 0.5)
        self.min_tracking_confidence = self.config.get('mediapipe', {}).get('min_tracking_confidence', 0.5)
        
        # Получаем путь к модели
        model_path = self._get_model_path()
        
        # Инициализация MediaPipe Gesture Recognizer
        base_options = python.BaseOptions(
            model_asset_path=model_path,
            delegate=python.BaseOptions.Delegate.CPU  # Можно использовать GPU если доступно
        )
        
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.IMAGE,  # IMAGE или VIDEO
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence
        )
        
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        
        print("✓ MediaPipe Gesture Recognizer инициализирован")
    
    def _get_model_path(self) -> str:
        """
        Получает путь к модели MediaPipe Gesture Recognizer.
        Если модель не найдена, скачивает встроенную модель.
        """
        # MediaPipe Tasks требует путь к модели .task файлу
        # Можно указать свой путь, если есть кастомная модель
        custom_path = self.config.get('mediapipe', {}).get('model_path')
        if custom_path and os.path.exists(custom_path):
            return custom_path
        
        # Используем встроенную модель MediaPipe
        # MediaPipe автоматически скачает модель при первом использовании
        # Но для этого нужно указать путь или использовать bundle
        import mediapipe as mp
        # Получаем путь к пакету mediapipe для поиска встроенной модели
        mp_path = os.path.dirname(mp.__file__)
        model_path = os.path.join(mp_path, 'tasks', 'models', 'gesture_recognizer.task')
        
        # Если встроенная модель не найдена, используем URL для скачивания
        if not os.path.exists(model_path):
            # MediaPipe автоматически скачает модель по URL при первом использовании
            # URL для встроенной модели MediaPipe Gesture Recognizer
            return "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
        
        return model_path
    
    def recognize(self, image: np.ndarray, return_all: bool = False) -> Dict:
        """
        Распознавание жеста на изображении с использованием MediaPipe.
        
        Args:
            image: Изображение в формате BGR (OpenCV) или RGB
            return_all: Если True, возвращает все обнаруженные жесты
        
        Returns:
            Словарь с результатами:
            - gesture: Название жеста (str)
            - confidence: Уверенность (float)
            - landmarks: Ключевые точки руки (если доступны)
            - all_predictions: Все обнаруженные жесты (если return_all=True)
        """
        # Конвертация BGR -> RGB если нужно
        if len(image.shape) == 3 and image.shape[2] == 3:
            # Проверяем, BGR или RGB
            # MediaPipe ожидает RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
        
        # Создание MediaPipe Image
        # MediaPipe Tasks требует использование правильного класса Image
        from mediapipe.tasks.python.vision import Image as MPImage
        # MediaPipe ImageFormat - используем SRGB
        from mediapipe import ImageFormat
        mp_image = MPImage(image_format=ImageFormat.SRGB, data=image_rgb)
        
        # Распознавание жестов
        recognition_result = self.recognizer.recognize(mp_image)
        
        if not recognition_result.gestures or len(recognition_result.gestures) == 0:
            # Не обнаружено жестов
            return {
                'gesture': 'no_gesture',
                'confidence': 0.0,
                'landmarks': None,
                'low_confidence': True
            }
        
        # Получаем первый жестовый результат (обычно самый уверенный)
        top_gesture = recognition_result.gestures[0][0]  # [0] - первый класс, [0] - первый элемент списка
        gesture_name = top_gesture.category_name
        confidence = top_gesture.score
        
        # Маппинг на стандартные названия
        mapped_gesture = self.GESTURE_MAPPING.get(gesture_name, gesture_name.lower())
        
        if mapped_gesture is None:
            # Игнорируем нежелательные жесты
            return {
                'gesture': 'no_gesture',
                'confidence': 0.0,
                'landmarks': None,
                'low_confidence': True
            }
        
        # Получаем landmarks если доступны
        landmarks = None
        if recognition_result.hand_landmarks:
            landmarks = self._extract_landmarks(recognition_result.hand_landmarks[0])
        
        result = {
            'gesture': mapped_gesture if confidence >= self.confidence_threshold else 'no_gesture',
            'confidence': float(confidence),
            'landmarks': landmarks,
            'low_confidence': confidence < self.confidence_threshold,
            'original_gesture': gesture_name  # Оригинальное название от MediaPipe
        }
        
        if return_all and recognition_result.gestures:
            # Все обнаруженные жесты
            all_predictions = []
            for gesture_list in recognition_result.gestures:
                for gesture in gesture_list:
                    mapped = self.GESTURE_MAPPING.get(gesture.category_name, gesture.category_name.lower())
                    if mapped:
                        all_predictions.append({
                            'gesture': mapped,
                            'confidence': float(gesture.score),
                            'original_gesture': gesture.category_name
                        })
            
            # Сортировка по уверенности
            all_predictions.sort(key=lambda x: x['confidence'], reverse=True)
            result['all_predictions'] = all_predictions
        
        return result
    
    def _extract_landmarks(self, hand_landmarks) -> Optional[List[Dict]]:
        """
        Извлекает координаты ключевых точек руки.
        
        Args:
            hand_landmarks: Объект landmarks от MediaPipe
        
        Returns:
            Список словарей с координатами точек или None
        """
        try:
            landmarks_list = []
            if hasattr(hand_landmarks, 'landmark'):
                for landmark in hand_landmarks.landmark:
                    landmarks_list.append({
                        'x': float(landmark.x),
                        'y': float(landmark.y),
                        'z': float(landmark.z)
                    })
                return landmarks_list
        except Exception as e:
            print(f"Ошибка извлечения landmarks: {e}")
        return None
    
    def draw_landmarks(self, image: np.ndarray, landmarks) -> np.ndarray:
        """
        Рисует landmarks на изображении.
        
        Args:
            image: Изображение для рисования
            landmarks: Landmarks от MediaPipe
        
        Returns:
            Изображение с нарисованными landmarks
        """
        if not landmarks:
            return image
        
        # Копируем изображение
        annotated_image = image.copy()
        
        # Конвертация в RGB для MediaPipe
        if len(annotated_image.shape) == 3 and annotated_image.shape[2] == 3:
            annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
        
        # Рисование landmarks
        # MediaPipe предоставляет утилиты для рисования
        try:
            from mediapipe import solutions
            solutions.drawing_utils.draw_landmarks(
                annotated_image,
                landmarks,
                solutions.hands.HAND_CONNECTIONS
            )
        except Exception:
            # Простой способ рисования точек
            if hasattr(landmarks, 'landmark'):
                h, w = annotated_image.shape[:2]
                for landmark in landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    cv2.circle(annotated_image, (x, y), 5, (0, 255, 0), -1)
        
        # Обратная конвертация в BGR
        if len(annotated_image.shape) == 3:
            annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR)
        
        return annotated_image
    
    def get_supported_gestures(self) -> List[str]:
        """
        Возвращает список поддерживаемых жестов MediaPipe.
        """
        return list(set([v for v in self.GESTURE_MAPPING.values() if v]))


if __name__ == "__main__":
    # Тест инициализации
    try:
        recognizer = MediaPipeGestureRecognizer()
        print("✓ MediaPipe Gesture Recognizer успешно инициализирован")
        print(f"Поддерживаемые жесты: {recognizer.get_supported_gestures()}")
    except Exception as e:
        print(f"✗ Ошибка: {e}")

