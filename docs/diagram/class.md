# Class Diagram

## 1. Lapisan Service & ML (aktif)

```mermaid
classDiagram
    direction LR

    class DetectionService {
        -_instance : DetectionService$
        +device : torch.device
        +default_backbone : str
        +models : Dict
        +detectors : Dict
        +get_instance()$ DetectionService
        +get_detector(backbone_name) DentalDetector
        +run_detection(image_path, backbone, with_gradcam, target_class, label_path) Dict
        +cleanup()
    }

    class DentalDetector {
        +model : YOLO
        +device
        +conf_threshold : float = 0.25
        +nms_threshold : float = 0.45
        +class_names : Dict
        +is_ultralytics : bool
        +gradcam : UltralyticsGradCAM
        +detect(image_path) Dict
        +detect_with_gradcam(image_path, img_size, target_class, all_classes) Dict
        +save_results(result, output_dir, prefix) Dict
        +cleanup()
    }

    class UltralyticsGradCAM {
        +model
        +target_layer : nn.Module
        -_find_neck_layer(root) nn.Module
        -_find_sppf_layer(root) nn.Module
        -_save_features()
        -_save_gradients()
        +generate(...) ndarray
        +generate_batch_classes(...) Dict
        +generate_multi_class(...) Dict
        +remove_hooks()
    }

    class GradCAM {
        +model
        +target_layer
        +generate(...) ndarray
        +generate_multi_class(...) Dict
        +remove_hooks()
    }
    class GradCAMPlusPlus {
        +generate(...) ndarray
    }

    class GeminiService {
        +model
        +is_available : bool
        +chat(message, detection_context, history) Dict
        +explain_detection(detection_result) Dict
        +validate_dental_xray(image_path) Dict
        -_build_prompt(message, ctx) str
        -_build_history(history) List
        -_fallback_response(message, ctx) Dict
        -_check_color_saturation_heuristic(path)$ Dict
        -_heuristic_fallback_validation(path)$ Dict
    }

    class SupabaseService {
        +client
        +is_connected : bool
        +sign_up(fullname, email, password, str_number, clinic_institution) Dict
        +sign_in(email, password) Dict
        +get_user_by_id(user_id) Dict
        +update_profile(user_id, fullname, avatar_url) Dict
        +update_password(user_id, current, new) Dict
        +get_user_stats(user_id) Dict
        +get_all_doctors(status_filter, search_query) List
        +get_doctor_stats() Dict
        +approve_doctor(user_id) Dict
        +reject_doctor(user_id) Dict
        +reset_doctor_password(user_id, new_password) Dict
        +delete_doctor(user_id) Dict
        +save_detection(data) bool
        +get_history(user_id, limit) List
        +get_detection_by_id(result_id, user_id) Dict
        +update_chat_history(result_id, chat_history, user_id) bool
        +update_gemini_analysis(result_id, text, user_id) bool
        +delete_detection(result_id, user_id) bool
        +create_chat_session(user_id, session_id, title, chat_history)
        +get_chat_session(session_id, user_id) Dict
        +update_chat_session_history(session_id, chat_history, user_id) bool
        +delete_chat_session(session_id, user_id) bool
        +get_all_chat_sessions(user_id) List
    }

    class ClassCatalog {
        <<module>>
        +CLASS_CATALOG_DATA : Dict
        +sync_class_catalog_images() int
        +get_class_info(class_name) Dict
        +get_full_catalog(ordered_class_names) List
    }

    class Visualize {
        <<module>>
        +get_class_color(cls_id)
        +overlay_heatmap()
        +create_pure_heatmap()
        +draw_detections()
        +create_comparison_grid()
        +draw_ground_truth()
        +save_visualization()
    }

    DetectionService "1" o-- "*" DentalDetector : cache per backbone
    DentalDetector "1" *-- "1" UltralyticsGradCAM
    DentalDetector ..> Visualize : uses
    GradCAMPlusPlus --|> GradCAM
    DentalDetector ..> GradCAM : model kustom (legacy)
    DetectionService ..> ClassCatalog : get_available_classes
```

## 2. Blueprint & Ketergantungan Service

```mermaid
classDiagram
    direction TB
    class main_bp {
        +index()
        +about()
    }
    class auth_bp {
        +login()
        +register()
        +logout()
        +profile()
        +change_password()
        +login_required(f)$
        +admin_required(f)$
    }
    class detection_bp {
        +get_available_backbones()
        +upload_page()
        +run_detection()
        +api_explain(result_id)
        +result_page(result_id)
        +upload_ground_truth(result_id)
        +history_page()
        +delete_detection(result_id)
        +serve_result_file(filename)
    }
    class chatbot_bp {
        +chat_page()
        +get_sessions()
        +get_session_detail(session_id)
        +delete_session(session_id)
        +send_message()
        +reset_chat()
        +explain_detection()
    }
    class admin_bp {
        +dashboard()
        +approve_user(user_id)
        +reject_user(user_id)
        +reset_password(user_id)
        +delete_user(user_id)
    }

    main_bp ..> ClassCatalog
    auth_bp ..> SupabaseService
    admin_bp ..> SupabaseService
    detection_bp ..> DetectionService
    detection_bp ..> GeminiService
    detection_bp ..> SupabaseService
    chatbot_bp ..> GeminiService
    chatbot_bp ..> SupabaseService
```

## 3. Arsitektur Model Kustom (legacy / riset, `model/`)

Modul ini dipertahankan untuk dokumentasi riset (Fase 2) dan unit test. Inferensi produksi memakai checkpoint Ultralytics.

```mermaid
classDiagram
    class YOLOv8ResNet {
        +backbone : ResNetBackbone
        +neck : PANFPN
        +head : DetectionHead
        +forward(x)
        +postprocess(preds, conf, nms)
        +predict(x)
        +count_parameters() Dict
        +model_info() str
    }
    class ResNetBackbone {
        +forward(x) C3_C4_C5
    }
    class PANFPN {
        +sppf : SPPF
        +forward(feats) P3_N4_N5
    }
    class DetectionHead {
        +reg_max : int = 16
        +forward(feats)
    }
    class DFL
    class SPPF
    class C2f
    class Bottleneck
    class ConvBnAct
    class YOLOv8Loss {
        +box_loss CIoU
        +cls_loss BCE
        +dfl_loss DFL
    }
    class TaskAlignedAssigner
    class DentalDataset
    class Trainer
    class Evaluator

    YOLOv8ResNet *-- ResNetBackbone
    YOLOv8ResNet *-- PANFPN
    YOLOv8ResNet *-- DetectionHead
    PANFPN *-- SPPF
    PANFPN o-- C2f
    C2f o-- Bottleneck
    Bottleneck o-- ConvBnAct
    DetectionHead *-- DFL
    YOLOv8Loss *-- TaskAlignedAssigner
    Trainer ..> YOLOv8ResNet
    Trainer ..> YOLOv8Loss
    Trainer ..> DentalDataset
    Evaluator ..> YOLOv8ResNet
```
