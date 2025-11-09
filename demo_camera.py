"""
Демо-скрипт для распознавания жестов с камеры в реальном времени.
Использует предобученную модель ResNet152 из HaGRID.
Оптимизировано для производительности.
"""

import cv2
import argparse
import sys
import os
import time
import torch

# Добавляем путь к src
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.gesture_recognizer import GestureRecognizerSystem
import yaml
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Демо распознавания жестов с камеры')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='Путь к конфигурационному файлу')
    parser.add_argument('--model', type=str, default=None,
                        help='Путь к файлу модели (опционально)')
    parser.add_argument('--source', type=int, default=None,
                        help='Источник камеры (по умолчанию из config)')
    parser.add_argument('--show-all', action='store_true',
                        help='Показать все предсказания с вероятностями')
    
    args = parser.parse_args()
    
    # Загрузка конфигурации
    with open(args.config, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Проверка GPU
    use_cuda = torch.cuda.is_available() and config['model']['device'] == 'cuda'
    if use_cuda:
        device_name = torch.cuda.get_device_name(0)
        print(f"✓ GPU доступна: {device_name}")
    else:
        device_name = "CPU"
        if config['model']['device'] == 'cuda':
            print("⚠️  Внимание: CUDA запрошена, но недоступна. Используется CPU (будет медленнее)")
        else:
            print(f"✓ Используется: {device_name}")
    
    # Инициализация системы распознавания
    print("Инициализация системы распознавания жестов...")
    recognizer_system = GestureRecognizerSystem(args.config, args.model)
    
    # Настройки камеры
    camera_source = args.source if args.source is not None else config['camera']['source']
    camera_width = config['camera']['width']
    camera_height = config['camera']['height']
    process_every_n = config['camera'].get('process_every_n_frames', 1)
    
    # Открытие камеры
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        print(f"Ошибка: Не удалось открыть камеру {camera_source}")
        return
    
    # Установка разрешения
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_height)
    
    # Установка FPS (для оптимизации)
    cap.set(cv2.CAP_PROP_FPS, config['camera'].get('fps', 30))
    
    # Система фиксации жестов
    gesture_fixation_time = 0.5  # Время фиксации в секундах (полсекунды)
    gesture_change_confirmation_time = 0.1  # Время подтверждения смены жеста в секундах (настраивается)
    
    print(f"Камера открыта ({camera_width}x{camera_height})")
    print(f"Обработка: каждый {process_every_n}-й кадр (для производительности)")
    print("Нажмите 'q' для выхода, 's' для сохранения скриншота")
    print("Используйте ползунки для регулирования яркости, контраста и других параметров")
    print("Используйте ползунок 'Confidence Threshold' для настройки порога фиксации жеста")
    print(f"Жест будет зафиксирован, если распознается {gesture_fixation_time:.1f} секунд с уверенностью выше порога")
    print(f"Для сброса фиксации другой жест должен быть активен {gesture_change_confirmation_time:.1f} секунд\n")
    
    # Создание окна с ползунками
    window_name = 'Gesture Recognition - ResNet152'
    cv2.namedWindow(window_name)
    
    # Инициализация значений ползунков (по умолчанию нейтральные)
    def nothing(x):
        pass
    
    # Создание ползунков для видео
    cv2.createTrackbar('Brightness', window_name, 50, 100, nothing)   # 0-100 (50 = нейтрально)
    cv2.createTrackbar('Contrast', window_name, 50, 100, nothing)       # 0-100 (50 = нейтрально)
    cv2.createTrackbar('Saturation', window_name, 50, 100, nothing)   # 0-100 (50 = нейтрально)
    cv2.createTrackbar('Hue', window_name, 50, 100, nothing)          # 0-100 (50 = нейтрально)
    
    # Ползунок для порога уверенности фиксации жеста (0-100, где 50 = 0.5, 100 = 1.0)
    cv2.createTrackbar('Confidence Threshold', window_name, 50, 100, nothing)  # 0-100 (50 = 0.5)
    
    # Ползунок для времени подтверждения смены жеста (0-100, где 10 = 0.1 сек, 100 = 1.0 сек)
    cv2.createTrackbar('Change Confirm Time', window_name, 10, 100, nothing)  # 0-100 (10 = 0.1 сек)
    
    frame_count = 0
    fps_counter = 0
    fps_time = time.time()
    fps_value = 0.0
    last_result = None
    last_gesture = "processing..."
    last_confidence = 0.0
    
    # Система фиксации жестов
    gesture_tracker = {}  # Словарь для отслеживания жестов: {gesture_name: (start_time, confidence)}
    fixed_gesture = None  # Зафиксированный жест
    last_printed_gesture = None  # Последний напечатанный жест (для избежания повторной печати)
    fixation_start_time = None  # Время начала текущей фиксации
    
    # Система подтверждения смены жеста (защита от случайных сбросов)
    pending_gesture = None  # Жест, который возможно меняется
    pending_gesture_start_time = None  # Время начала нового жеста
    
    while True:
        ret, frame_original = cap.read()
        if not ret:
            print("Ошибка: Не удалось прочитать кадр")
            break
        
        # Получение значений с ползунков
        brightness = cv2.getTrackbarPos('Brightness', window_name)
        contrast = cv2.getTrackbarPos('Contrast', window_name)
        saturation = cv2.getTrackbarPos('Saturation', window_name)
        hue = cv2.getTrackbarPos('Hue', window_name)
        
        # Получение порога уверенности для фиксации (0-100 -> 0.0-1.0)
        confidence_threshold_slider = cv2.getTrackbarPos('Confidence Threshold', window_name)
        fixation_confidence_threshold = confidence_threshold_slider / 100.0  # Преобразуем в 0.0-1.0
        
        # Получение времени подтверждения смены жеста (0-100 -> 0.0-1.0 сек)
        change_confirm_slider = cv2.getTrackbarPos('Change Confirm Time', window_name)
        gesture_change_confirmation_time = (change_confirm_slider / 100.0) * 1.0  # 0.0-1.0 секунд
        
        # Применение корректировок к кадру
        # Brightness: -50 до +50 (0-100 -> -50 до +50)
        brightness_adj = (brightness - 50) * 2  # -100 до +100
        
        # Contrast: 0.0 до 2.0 (0-100 -> 0.0 до 2.0)
        contrast_adj = contrast / 50.0  # 0.0 до 2.0
        
        # Применение яркости и контраста
        frame_adjusted = cv2.convertScaleAbs(frame_original, alpha=contrast_adj, beta=brightness_adj)
        
        # Применение насыщенности и оттенка (работаем в HSV)
        if saturation != 50 or hue != 50:
            hsv = cv2.cvtColor(frame_adjusted, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            
            # Saturation: 0.0 до 2.0 (0-100 -> 0.0 до 2.0)
            saturation_adj = saturation / 50.0
            s = cv2.convertScaleAbs(s, alpha=saturation_adj, beta=0)
            
            # Hue: смещение оттенка (-50 до +50)
            hue_adj = (hue - 50) * 1.8  # -90 до +90 градусов
            if hue_adj != 0:
                h = (h.astype(np.int16) + int(hue_adj)).astype(np.uint8)
            
            hsv_adjusted = cv2.merge([h, s, v])
            frame_adjusted = cv2.cvtColor(hsv_adjusted, cv2.COLOR_HSV2BGR)
        
        # ВАЖНО: Сохраняем оригинальный кадр для отображения
        # и скорректированный кадр для модели
        frame_for_display = frame_adjusted.copy()
        frame_for_model = frame_adjusted.copy()  # Модель получает скорректированный кадр
        
        # Используем скорректированный кадр для отображения
        frame = frame_for_display
        
        frame_count += 1
        fps_counter += 1
        
        # Расчет FPS
        if fps_counter >= 30:
            elapsed = time.time() - fps_time
            fps_value = fps_counter / elapsed if elapsed > 0 else 0
            fps_counter = 0
            fps_time = time.time()
        
        # Распознавание жеста (не каждый кадр, для производительности)
        # ВАЖНО: Модель получает скорректированный кадр с примененными настройками
        if frame_count % process_every_n == 0:
            start_time = time.time()
            try:
                # ВАЖНО: Передаем скорректированный кадр в модель (с примененными настройками яркости/контраста/насыщенности)
                result = recognizer_system.recognize(frame_for_model.copy(), return_all=args.show_all)
                inference_time = (time.time() - start_time) * 1000  # в миллисекундах
                
                # Поддержка разных форматов результатов (ResNet, MediaPipe, Combined)
                if result:
                    # Приоритет: combined_gesture > resnet_gesture > mediapipe_gesture > static_gesture
                    if 'combined_gesture' in result and result['combined_gesture']:
                        static_result = result['combined_gesture']
                    elif 'resnet_gesture' in result and result['resnet_gesture']:
                        static_result = result['resnet_gesture']
                    elif 'mediapipe_gesture' in result and result['mediapipe_gesture']:
                        static_result = result['mediapipe_gesture']
                    elif 'static_gesture' in result and result['static_gesture']:
                        static_result = result['static_gesture']
                    else:
                        static_result = None
                    
                    if static_result:
                        last_gesture = static_result.get('gesture', 'unknown')
                        last_confidence = static_result.get('confidence', 0.0)
                        last_result = result
                    
                    # Обработка результатов динамических жестов
                    if 'dynamic_gesture' in result and result['dynamic_gesture']:
                        dynamic_result = result['dynamic_gesture']
                        dynamic_gesture = dynamic_result.get('gesture')
                        if dynamic_gesture:
                            print(f"🎬 Динамический жест: {dynamic_gesture} (confidence: {dynamic_result.get('confidence', 0.0):.2%})")
            except Exception as e:
                print(f"Ошибка распознавания: {e}")
        
        # Фиксация жестов - проверяем на КАЖДОМ кадре (для плавного отслеживания времени)
        # Используем последний результат распознавания
        if last_result is not None and last_gesture != "processing..." and last_gesture != "unknown":
            # Фиксация жестов - проверяем только если уверенность выше порога
            if last_confidence >= fixation_confidence_threshold:
                current_gesture = last_gesture
                current_time = time.time()
                
                # Проверяем, изменился ли жест относительно активного (fixed_gesture или pending_gesture)
                active_gesture = fixed_gesture if fixed_gesture else pending_gesture
                
                if current_gesture != active_gesture:
                    # Жест изменился - проверяем подтверждение смены
                    if pending_gesture is None or pending_gesture != current_gesture:
                        # Начинаем отслеживание нового жеста для подтверждения
                        pending_gesture = current_gesture
                        pending_gesture_start_time = current_time
                    else:
                        # Тот же новый жест продолжается - проверяем время подтверждения
                        if pending_gesture_start_time:
                            elapsed_pending = current_time - pending_gesture_start_time
                            if elapsed_pending >= gesture_change_confirmation_time:
                                # Подтверждена смена жеста - сбрасываем фиксацию
                                if fixed_gesture is not None:
                                    gesture_tracker = {}
                                    fixation_start_time = None
                                fixed_gesture = None
                                # Сбрасываем pending, теперь это активный жест
                                pending_gesture = None
                                pending_gesture_start_time = None
                else:
                    # Жест не изменился - сбрасываем pending если был
                    if pending_gesture is not None:
                        pending_gesture = None
                        pending_gesture_start_time = None
                
                # Отслеживаем текущий активный жест (не pending!)
                # Используем fixed_gesture если он установлен, иначе current_gesture
                gesture_to_track = fixed_gesture if fixed_gesture else current_gesture
                
                if gesture_to_track not in gesture_tracker:
                    # Новый жест - начинаем отслеживание
                    gesture_tracker[gesture_to_track] = (current_time, last_confidence)
                    fixation_start_time = current_time
                else:
                    # Жест продолжается - обновляем максимальную уверенность
                    start_time, max_conf = gesture_tracker[gesture_to_track]
                    gesture_tracker[gesture_to_track] = (start_time, max(max_conf, last_confidence))
                    # Синхронизируем fixation_start_time с временем из трекера
                    if fixation_start_time != start_time:
                        fixation_start_time = start_time
                
                # Проверяем, прошло ли время фиксации (только для зафиксированного жеста)
                if fixation_start_time and gesture_to_track in gesture_tracker and not pending_gesture:
                    elapsed_time = current_time - fixation_start_time
                    if elapsed_time >= gesture_fixation_time:
                        # Жест зафиксирован!
                        _, max_confidence = gesture_tracker[gesture_to_track]
                        
                        # Печатаем только если жест изменился
                        if gesture_to_track != last_printed_gesture:
                            print(f"\n{'='*60}")
                            print(f"✓ ЖЕСТ ЗАФИКСИРОВАН: {gesture_to_track.upper()}")
                            print(f"  Уверенность: {max_confidence:.2%}")
                            print(f"  Время фиксации: {gesture_fixation_time:.1f} сек")
                            print(f"  Порог уверенности: {fixation_confidence_threshold:.0%}")
                            print(f"{'='*60}\n")
                            
                            last_printed_gesture = gesture_to_track
                            fixed_gesture = gesture_to_track
                            
                            # После фиксации сбрасываем трекер и начинаем отсчет заново
                            gesture_tracker = {}
                            fixation_start_time = current_time  # Начинаем отсчет заново
            else:
                # Уверенность ниже порога - сбрасываем отслеживание
                if fixation_start_time:
                    elapsed = time.time() - fixation_start_time
                    if elapsed > 0.2:  # Небольшая задержка перед сбросом (чтобы избежать дрожания)
                        gesture_tracker = {}
                        fixation_start_time = None
                        fixed_gesture = None
                        pending_gesture = None
                        pending_gesture_start_time = None
        
        # Используем последний результат для отображения
        gesture = last_gesture
        confidence = last_confidence
        
        # Отрисовка результата
        # Фон для текста (полупрозрачный) - увеличен для информации о фиксации
        overlay = frame.copy()
        # Высота зависит от наличия динамического жеста и информации о фиксации
        info_height = 310 if (fixation_start_time or (last_result and 'dynamic_gesture' in last_result and last_result.get('dynamic_gesture'))) else 235
        cv2.rectangle(overlay, (10, 10), (420, info_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.rectangle(frame, (10, 10), (420, info_height), (255, 255, 255), 2)
        
        # Текст с жестом
        text = f"Gesture: {gesture}"
        confidence_text = f"Confidence: {confidence:.2%}"
        fps_text = f"FPS: {fps_value:.1f}"
        device_text = f"Device: {device_name}"
        mode_text = "Mode: Full Frame"
        
        # Цвет в зависимости от уверенности
        confidence_color = (0, 255, 0) if confidence >= 0.7 else (255, 255, 0) if confidence >= 0.5 else (255, 0, 0)
        
        # Предупреждение для низкой уверенности (используем last_result, который всегда определён)
        if last_result and 'static_gesture' in last_result and last_result['static_gesture'].get('low_confidence', False):
            text += " (LOW)"
        
        cv2.putText(frame, text, (20, 35), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, confidence_color, 2)
        cv2.putText(frame, confidence_text, (20, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(frame, mode_text, (20, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        cv2.putText(frame, fps_text, (20, 110),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(frame, device_text, (20, 135),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        
        if frame_count % process_every_n == 0 and 'inference_time' in locals():
            inference_text = f"Inference: {inference_time:.0f}ms"
            cv2.putText(frame, inference_text, (20, 160),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        
        # Отображение текущих значений ползунков
        controls_text = f"Controls: B={brightness} C={contrast} S={saturation} H={hue}"
        cv2.putText(frame, controls_text, (20, 185),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        
        # Отображение информации о фиксации жеста
        fixation_info_y = 210
        
        # Отображение прогресса фиксации
        # Используем данные из трекера если доступны, иначе из fixation_start_time
        gesture_to_display = fixed_gesture if fixed_gesture else last_gesture
        fixation_start_display = None
        
        # Показываем прогресс только если нет pending жеста (т.е. жест стабилен)
        if not pending_gesture and gesture_to_display != "processing..." and gesture_to_display in gesture_tracker:
            fixation_start_display, _ = gesture_tracker[gesture_to_display]
        elif not pending_gesture and fixation_start_time:
            fixation_start_display = fixation_start_time
        
        # Отображение прогресса фиксации или подтверждения смены жеста
        if pending_gesture and pending_gesture_start_time:
            # Показываем подтверждение смены жеста
            current_time = time.time()
            elapsed_pending = current_time - pending_gesture_start_time
            pending_progress = min(elapsed_pending / gesture_change_confirmation_time, 1.0)
            
            pending_text = f"Changing to: {pending_gesture} ({pending_progress:.0%})"
            cv2.putText(frame, pending_text, (20, fixation_info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 2)  # Оранжевый цвет
            
            fixation_info_y += 30
        elif fixation_start_display and gesture_to_display != "processing..." and last_confidence >= fixation_confidence_threshold:
            # Показываем прогресс фиксации
            current_time = time.time()
            elapsed = current_time - fixation_start_display
            progress = min(elapsed / gesture_fixation_time, 1.0)  # 0.0 до 1.0
            
            progress_text = f"Fixation: {gesture_to_display} ({progress:.0%})"
            progress_color = (0, 255, 0) if progress >= 1.0 else (0, 255, 255)
            cv2.putText(frame, progress_text, (20, fixation_info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, progress_color, 2)
            
            # Индикатор прогресса
            bar_width = 200
            bar_height = 5
            bar_x = 20
            bar_y = fixation_info_y + 25
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (100, 100, 100), -1)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), progress_color, -1)
            
            fixation_info_y += 45
        elif last_gesture != "processing..." and last_confidence < fixation_confidence_threshold:
            # Уверенность ниже порога
            threshold_text = f"Low confidence: {last_confidence:.0%} < {fixation_confidence_threshold:.0%}"
            cv2.putText(frame, threshold_text, (20, fixation_info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
            fixation_info_y += 25
        elif not fixation_start_time and last_gesture != "processing..." and last_confidence >= fixation_confidence_threshold:
            # Жест распознан, но фиксация еще не началась (ожидание стабильности)
            waiting_text = f"Waiting for stable: {last_gesture}"
            cv2.putText(frame, waiting_text, (20, fixation_info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
            fixation_info_y += 25
        
        # Отображение порога уверенности
        threshold_text = f"Confidence Threshold: {fixation_confidence_threshold:.0%}"
        cv2.putText(frame, threshold_text, (20, fixation_info_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        fixation_info_y += 20
        
        # Отображение динамического жеста если есть
        last_dynamic_gesture = None
        last_dynamic_confidence = 0.0
        if last_result and 'dynamic_gesture' in last_result and last_result['dynamic_gesture']:
            dynamic_result = last_result['dynamic_gesture']
            last_dynamic_gesture = dynamic_result.get('gesture')
            if last_dynamic_gesture:
                last_dynamic_confidence = dynamic_result.get('confidence', 0.0)
        
        if last_dynamic_gesture:
            dynamic_text = f"Dynamic: {last_dynamic_gesture} ({last_dynamic_confidence:.0%})"
            cv2.putText(frame, dynamic_text, (20, fixation_info_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            fixation_info_y += 25
        
        # Если показать все предсказания
        if args.show_all and last_result and 'static_gesture' in last_result:
            static_result = last_result['static_gesture']
            if 'all_predictions' in static_result:
                all_preds = static_result['all_predictions'][:5]  # Топ-5
                y_offset = 170
                cv2.rectangle(frame, (10, y_offset-5), (380, y_offset + len(all_preds)*20 + 5), (0, 0, 0), -1)
                for i, pred in enumerate(all_preds):
                    pred_text = f"{i+1}. {pred['gesture']}: {pred['confidence']:.2%}"
                    cv2.putText(frame, pred_text, (20, y_offset + i * 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # Отображение кадра
        cv2.imshow(window_name, frame)
        
        # Обработка клавиш
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Сохранение скриншота
            filename = f"screenshot_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Скриншот сохранен: {filename}")
    
    # Освобождение ресурсов
    cap.release()
    cv2.destroyAllWindows()
    print("Распознавание жестов завершено")


if __name__ == "__main__":
    main()
