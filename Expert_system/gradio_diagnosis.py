"""
Gradio Visualization Interface - YOLO Detection + RAG Diagnosis System
Provides interactive PV defect detection and expert diagnosis functionality
Supports bilingual interface (Chinese and English)
"""

import gradio as gr
import sys
import os
import cv2
import numpy as np
from pathlib import Path
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add project root directory to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Import required modules
from test_best import detect_single_image, display_results
from PV_Fault_Diagnosis_RAG import PVFaultDiagnosisRAG
from cache_manager import RAGCacheManager
from ultralytics import YOLO

# Text configuration
LANGUAGE_TEXTS = {
    "English": {
        "title": "🌞 PV Defect Detection & Diagnosis System",
        "subtitle": "Intelligent PV Defect Detection and Expert Diagnosis System based on AM-YOLOv13 and RAG Technology",
        "tabs": {
            "detection": "🔍 Defect Detection & Diagnosis",
            "management": "⚙️ System Management",
            "help": "❓ Help"
        },
        "inputs": {
            "image_upload": "Upload PV Image",
            "confidence_threshold": "Confidence Threshold",
            "enable_rag": "Enable Expert Diagnosis System",
            "detailed_analysis": "Detailed Analysis Mode",
            "detect_button": "🔍 Start Detection"
        },
        "outputs": {
            "detection_results": "Detection Results Image",
            "detection_report": "Detection Report",
            "expert_advice": "Expert Diagnosis System Analysis Results",
            "statistics": "Detection Statistics"
        },
        "management": {
            "yolo_model": "YOLO Model Management",
            "yolo_status": "YOLO Model Status",
            "load_yolo": "Load YOLO Model",
            "rag_system": "Expert Diagnosis System Management",
            "rag_status": "Expert Diagnosis System Status",
            "load_rag": "Load Expert Diagnosis System",
            "pdf_files": "PDF File Paths (one per line)",
            "system_info": "System Information",
            "cache_management": "Cache Management",
            "cache_status": "Cache Status",
            "refresh_cache": "Refresh Cache Status"
        },
        "help": {
            "title": "Usage Instructions",
            "init": "System Initialization",
            "detection": "Defect Detection",
            "results": "Result Interpretation",
            "features": "System Features",
            "defect_types": "Supported Defect Types",
            "notes": "Notes"
        }
    }
}

class GradioDiagnosisSystem:
    """Gradio Diagnosis System"""
    
    def __init__(self):
        self.model = None
        self.diagnosis_system = None
        self.cache_manager = None
        self.model_loaded = False
        self.rag_loaded = False
        self.current_language = "English"  # Default language
        self.api_key = None
        self.base_url = None
        self.model_name = "gpt-5-pro"  # Default model name
        
    def set_language(self, language):
        """Set current language"""
        self.current_language = language
        
    def get_text(self, category, key):
        """Get text in current language"""
        return LANGUAGE_TEXTS[self.current_language][category][key]
        
    def load_yolo_model(self, model_path):
        """Load AM-YOLO model"""
        try:
            if not model_path or not model_path.strip():
                return "❌ Please enter YOLO model path", {}
            
            if not os.path.exists(model_path):
                return f"❌ Model file does not exist: {model_path}", {}
            
            if not self.model_loaded or self.model is None:
                self.model = YOLO(model_path)
                self.model_loaded = True
            return "✅ AM-YOLO model loaded successfully", self.model.names
        except Exception as e:
            return f"❌ AM-YOLO model loading failed: {e}", {}
    
    def set_api_config(self, api_key, base_url, model_name):
        """Set API configuration"""
        self.api_key = api_key.strip() if api_key else None
        self.base_url = base_url.strip() if base_url else None
        self.model_name = model_name.strip() if model_name else "gpt-5-pro"
        if self.api_key and self.base_url:
            return f"✅ API configuration set\nModel name: {self.model_name}"
        else:
            return "⚠️ API configuration incomplete, please fill in API key and base_url"
    
    def load_rag_system(self, pdf_files, api_key, base_url, model_name):
        """Load RAG expert system"""
        try:
            # First set API configuration
            if not api_key or not base_url:
                return "❌ Please set API key and base_url first", []
            
            self.set_api_config(api_key, base_url, model_name)
            
            if not self.rag_loaded:
                # Check PDF files
                pdf_list = [f.strip() for f in pdf_files.split('\n') if f.strip()] if isinstance(pdf_files, str) else pdf_files
                existing_files = [f for f in pdf_list if os.path.exists(f)]
                if existing_files:
                    # Check PDF file validity
                    valid_files = []
                    for pdf_file in existing_files:
                        file_size = os.path.getsize(pdf_file)
                        if file_size > 0:
                            # Check PDF file header
                            try:
                                with open(pdf_file, 'rb') as f:
                                    header = f.read(4)
                                    if header == b'%PDF':
                                        valid_files.append(pdf_file)
                                    else:
                                        print(f"Warning: {pdf_file} is not a valid PDF file")
                            except:
                                print(f"Warning: Unable to read {pdf_file}")
                        else:
                            print(f"Warning: {pdf_file} is empty")
                    
                    if valid_files:
                        self.cache_manager = RAGCacheManager()
                        cache_info = self.cache_manager.get_cache_info(valid_files)
                        
                        # Initialize expert diagnosis system
                        self.diagnosis_system = PVFaultDiagnosisRAG(
                            valid_files, 
                            api_key=self.api_key, 
                            base_url=self.base_url
                        )
                        self.rag_loaded = True
                        
                        status_msg = f"✅ Expert diagnosis system loaded successfully\n📊 Cache status: {cache_info['message']}\n📁 Valid PDF files: {len(valid_files)}\n🤖 Model: {self.model_name}"
                        if cache_info['status'] == 'cached':
                            status_msg += f"\n🚀 Using cache, size: {cache_info['size_mb']:.2f} MB"
                        elif cache_info['status'] == 'not_cached':
                            status_msg += "\n⚠️ First run will build vector database"
                        
                        return status_msg, valid_files
                    else:
                        return "❌ No valid PDF files found, please check file format", []
                else:
                    return "⚠️ No PDF files found, will use basic diagnosis mode", []
            else:
                return "✅ Expert diagnosis system already loaded", []
        except Exception as e:
            return f"❌ Expert diagnosis system loading failed: {e}", []
    
    def generate_detection_report(self, results, model_names):
        """Generate detection report"""
        if not results:
            return "No defects detected"
        
        total_detections = 0
        class_counts = {}
        detection_details = []
        
        for result in results:
            if hasattr(result, 'boxes') and result.boxes is not None:
                for box in result.boxes:
                    class_id = int(box.cls[0])
                    class_name = model_names[class_id]
                    confidence = float(box.conf[0])
                    
                    class_counts[class_name] = class_counts.get(class_name, 0) + 1
                    total_detections += 1
                    detection_details.append({
                        'class_name': class_name,
                        'confidence': confidence
                    })
        
        # Generate report (in English)
        report = f"AM-YOLOv13 PV Defect Detection Report:\n\n"
        report += f"Detected {total_detections} defects:\n\n"
        
        # Statistics by category
        for class_name, count in class_counts.items():
            avg_conf = sum([d['confidence'] for d in detection_details if d['class_name'] == class_name]) / count
            report += f"- {class_name}: {count} items (Average confidence: {avg_conf:.3f})\n"
        
        report += f"\nDetailed detection information:\n"
        for i, det in enumerate(detection_details, 1):
            report += f"{i}. {det['class_name']} (Confidence: {det['confidence']:.3f})\n"
        
        return report, class_counts, detection_details
    
    def clean_markdown_format(self, text):
        """Clean Markdown format characters to make output more concise"""
        import re
        
        # Clean various Markdown formats
        text = re.sub(r'#{1,6}\s*', '', text)  # Clean heading markers
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Clean bold markers
        text = re.sub(r'\*(.*?)\*', r'\1', text)  # Clean italic markers
        text = re.sub(r'`(.*?)`', r'\1', text)  # Clean code markers
        text = re.sub(r'---+\n?', '\n', text)  # Clean separators
        text = re.sub(r'\|.*?\|', '', text)  # Clean table markers
        text = re.sub(r'^\s*[-*+]\s*', '• ', text, flags=re.MULTILINE)  # Unify list markers
        text = re.sub(r'^\s*\d+\.\s*', '', text, flags=re.MULTILINE)  # Clean numbered lists
        text = re.sub(r'^\s*[-*+]\s*', '• ', text, flags=re.MULTILINE)  # Clean lists again
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Clean extra blank lines
        text = re.sub(r'^\s+', '', text, flags=re.MULTILINE)  # Clean leading spaces
        text = text.strip()
        
        return text
    
    def process_image(self, image, conf_threshold, use_rag):
        """Process image detection and diagnosis"""
        if image is None:
            return None, "Please upload an image", "", "", {}
        
        try:
            # 1. Check if model is loaded
            if not self.model_loaded or self.model is None:
                return None, "❌ Please load YOLO model in system management page first", "", "", {}
            else:
                model_names = self.model.names
            
            # 2. Save temporary image file
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_file:
                # Ensure image is in BGR format
                if len(image.shape) == 3 and image.shape[2] == 3:
                    # If RGB, convert to BGR
                    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                else:
                    image_bgr = image
                
                cv2.imwrite(tmp_file.name, image_bgr)
                temp_image_path = tmp_file.name
            
            # 3. Execute YOLO detection
            results = detect_single_image(self.model, temp_image_path, conf_threshold)
            
            # Clean up temporary file
            os.unlink(temp_image_path)
            
            if not results:
                return None, "❌ YOLO detection failed", "", "", {}
            
            # 4. Generate detection report
            detection_report, class_counts, detection_details = self.generate_detection_report(results, model_names)
            
            # 5. Get annotated image
            annotated_image = None
            if results and len(results) > 0:
                annotated_image = results[0].plot()
                annotated_image = cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB)
            
            # 6. Expert diagnosis system (if enabled)
            expert_advice = ""
            if use_rag and self.rag_loaded and self.diagnosis_system:
                try:
                    # Build English diagnosis query
                    diagnosis_query = f"""As a photovoltaic system fault diagnosis expert, please provide comprehensive diagnostic analysis and maintenance recommendations based on the following AM-YOLOv13 detection results:

Detection Results:
{detection_report}

Please provide detailed analysis in the following aspects:

1. **Defect Type Analysis**
   - Analyze the detected defect types and their characteristics
   - Assess the severity level and impact scope

2. **Root Cause Analysis**
   - Identify potential root causes of these defects
   - Consider environmental factors, material aging, installation issues, etc.

3. **Maintenance Recommendations**
   - Provide specific repair steps and methods
   - Recommend tools and materials needed
   - Suggest repair priority and timeline

4. **Preventive Measures**
   - How to prevent similar issues from recurring
   - Daily maintenance and inspection recommendations
   - System optimization suggestions

5. **Safety Considerations**
   - Safety protection measures during maintenance
   - Electrical safety precautions
   - High-altitude work safety requirements

6. **Economic Analysis**
   - Repair cost estimation
   - Replace vs repair decision recommendations
   - Long-term maintenance cost considerations

Please provide professional, detailed, and practical diagnostic recommendations in English."""
                    
                    # Call expert diagnosis system
                    expert_advice = self.diagnosis_system.diagnose_with_rag(
                        diagnosis_query, 
                        use_rag=True, 
                        model=self.model_name
                    )
                    
                    # Check returned results
                    if not expert_advice or expert_advice.strip() == "":
                        expert_advice = "❌ Expert system returned empty results, please check PDF knowledge base files.\n\n🔧 Basic diagnostic recommendations:\nPlease contact professional maintenance personnel for inspection based on detection results."
                    else:
                        # Clean Markdown format characters
                        expert_advice = self.clean_markdown_format(expert_advice)
                        # Add expert system identifier (in English)
                        expert_advice = f"🤖 Expert Diagnosis System Analysis Results:\n\n{expert_advice}\n\n💡 The above recommendations are based on photovoltaic technical documents and expert knowledge base"
                        
                except Exception as e:
                    error_msg = str(e)
                    if "zero-length" in error_msg or "empty document" in error_msg:
                        expert_advice = "❌ PDF knowledge base files are empty or corrupted, unable to perform expert diagnosis.\n\n🔧 Basic diagnostic recommendations:\nPlease contact professional maintenance personnel for inspection based on detection results.\n\n📋 Detected defect types:\n" + "\n".join([f"- {name}: {count} items" for name, count in class_counts.items()])
                    else:
                        expert_advice = f"❌ Expert diagnosis system error: {error_msg}\n\n🔧 Basic diagnostic recommendations:\nPlease contact professional maintenance personnel for inspection based on detection results."
            elif use_rag and not self.rag_loaded:
                expert_advice = "⚠️ Expert diagnosis system not loaded, please load RAG system in system management page first"
            else:
                expert_advice = "ℹ️ Expert diagnosis function not enabled"
            
            # 7. Generate statistics (in English)
            stats = {
                "Total Defects": len(detection_details),
                "Defect Types": len(class_counts),
                "Average Confidence": round(float(np.mean([d['confidence'] for d in detection_details])), 3) if detection_details else 0,
                "Highest Confidence": round(float(max([d['confidence'] for d in detection_details])), 3) if detection_details else 0
            }
            
            # Ensure valid JSON string is returned
            stats_json = json.dumps(stats, ensure_ascii=False, indent=2)
            if not stats_json or stats_json.strip() == "":
                stats_json = '{"Error": "Unable to generate statistics"}'
            
            return annotated_image, detection_report, expert_advice, stats_json, class_counts
            
        except Exception as e:
            error_msg = f"❌ Processing failed: {e}"
            return None, error_msg, "", '{"Error": "Processing failed"}', {}

# Create global diagnosis system instance
diagnosis_system = GradioDiagnosisSystem()

def create_interface():
    """Create Gradio interface"""
    
    with gr.Blocks(title="PV Defect Detection and Diagnosis System based on AM-YOLOv13", theme=gr.themes.Soft()) as interface:
        # Language selection area
        with gr.Row():
            gr.Markdown("### 🌐 Language Selection")
            language_selector = gr.Radio(
                choices=["English"],
                value="English",
                label="Select Language"
            )
        
        # Dynamic title
        title_display = gr.Markdown("""
        # 🌞 PV Defect Detection and Diagnosis System
        
        Intelligent PV Defect Detection and Expert Diagnosis System based on AM-YOLOv13 and RAG Technology
        """)
        
        with gr.Tabs():
            # Detection and diagnosis tab
            with gr.Tab("🔍 Defect Detection & Diagnosis"):
                with gr.Row():
                    with gr.Column(scale=1):
                        # Input area
                        gr.Markdown("### 📁 Input Settings")
                        image_input = gr.Image(
                            label="Upload PV Image",
                            type="numpy",
                            height=300
                        )
                        
                        conf_threshold = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.5,
                            step=0.05,
                            label="Confidence Threshold"
                        )
                        
                        use_rag = gr.Checkbox(
                            label="Enable Expert Diagnosis System",
                            value=True,
                            info="Use PV technical knowledge base for professional diagnosis analysis"
                        )
                        
                        detailed_analysis = gr.Checkbox(
                            label="Detailed Analysis Mode",
                            value=False,
                            info="Enable to provide more detailed analysis reports"
                        )
                        
                        detect_btn = gr.Button("🔍 Start Detection", variant="primary")
                    
                    with gr.Column(scale=1):
                        # Output area
                        gr.Markdown("### 📊 Detection Results")
                        annotated_output = gr.Image(
                            label="Detection Results Image",
                            height=300
                        )
                        
                        detection_report = gr.Textbox(
                            label="Detection Report",
                            lines=8,
                            max_lines=12,
                            interactive=False
                        )
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 🤖 Expert Diagnosis Recommendations")
                        expert_advice = gr.Textbox(
                            label="Expert Diagnosis System Analysis Results",
                            lines=10,
                            max_lines=15,
                            interactive=False
                        )
                    
                    with gr.Column():
                        gr.Markdown("### 📈 Statistics")
                        stats_output = gr.JSON(
                            label="Detection Statistics"
                        )
            
            # System management tab
            with gr.Tab("⚙️ System Management"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 🔑 API Configuration")
                        api_key_input = gr.Textbox(
                            label="API Key",
                            placeholder="Please enter your API key",
                            type="password",
                            lines=1
                        )
                        base_url_input = gr.Textbox(
                            label="API Base URL",
                            placeholder="https://your-api-url/v1/",
                            lines=1
                        )
                        model_name_input = gr.Textbox(
                            label="Model Name",
                            placeholder="gpt-5-pro",
                            value="gpt-5-pro",
                            lines=1
                        )
                        set_api_btn = gr.Button("Set API Configuration")
                        api_status = gr.Textbox(
                            label="API Configuration Status",
                            value="Not Set",
                            interactive=False
                        )
                        
                        gr.Markdown("### 🤖 AM-YOLO Model Management")
                        yolo_model_path = gr.Textbox(
                            label="YOLO Model Path",
                            placeholder="Please enter YOLO model file path (e.g., best.pt)",
                            lines=1
                        )
                        yolo_status = gr.Textbox(
                            label="AM-YOLO Model Status",
                            value="Not Loaded",
                            interactive=False
                        )
                        load_yolo_btn = gr.Button("Load AM-YOLO Model")
                        
                        gr.Markdown("### 📚 Expert Diagnosis System Management")
                        rag_status = gr.Textbox(
                            label="Expert Diagnosis System Status",
                            value="Not Loaded",
                            interactive=False
                        )
                        pdf_files_input = gr.Textbox(
                            label="PDF File Paths (one per line)",
                            placeholder="Please enter PDF file paths, one per line\nExample:\nD:\\path\\to\\file1.pdf\nD:\\path\\to\\file2.pdf",
                            lines=5
                        )
                        load_rag_btn = gr.Button("Load Expert Diagnosis System")
                    
                    with gr.Column():
                        gr.Markdown("### 📊 System Information")
                        model_info = gr.JSON(
                            label="Model Information"
                        )
                        
                        gr.Markdown("### 💾 Cache Management")
                        cache_info = gr.Textbox(
                            label="Cache Status",
                            interactive=False
                        )
                        refresh_cache_btn = gr.Button("Refresh Cache Status")
            
            # Help tab
            with gr.Tab("❓ Help"):
                gr.Markdown("""
                ### Usage Instructions
                
                #### 1. System Initialization
                - First, load the AM-YOLO model and expert diagnosis system in the "System Management" tab
                - AM-YOLO model is used for PV defect detection
                - Expert diagnosis system is used for professional analysis based on technical documents (requires PDF knowledge base)
                
                #### 2. Defect Detection
                - Upload PV images in the "Defect Detection & Diagnosis" tab
                - Adjust confidence threshold (recommended: 0.5)
                - Choose whether to enable expert diagnosis system
                - Click the "Start Detection" button
                
                #### 3. Result Interpretation
                - **Detection Results Image**: Shows annotated detection results
                - **Detection Report**: Detailed defect statistics
                - **Expert Diagnosis Recommendations**: Professional analysis based on PV technical documents, including:
                  - Defect type analysis
                  - Fault cause analysis
                  - Maintenance recommendations
                  - Preventive measures
                  - Safety considerations
                  - Economic analysis
                - **Statistics**: JSON format statistics of detection data
                
                #### 4. System Features
                - **Smart Cache**: Automatically manages vector database cache
                - **Real-time Detection**: Supports multiple image formats
                - **AM-YOLO Model**: High-precision detection based on improved YOLO algorithm
                - **Expert Diagnosis System**: Intelligent analysis based on PV technical documents
                - **Multi-dimensional Analysis**: Comprehensive analysis from technical, safety, and economic perspectives
                - **Visualization Results**: Intuitive detection result display
                
                ### Supported Defect Types
                - **Crack**: Crack defects
                - **Grid**: Grid defects  
                - **Spot**: Hot spot defects
                
                ### Notes
                - Ensure images are clear with sufficient lighting
                - Recommend using high-resolution images
                - Expert diagnosis system requires valid PDF knowledge base files
                - First run may take longer to build vector database cache
                - Expert diagnosis results are based on technical documents, for reference only
                """)
        
        # Event handlers
        def set_api_config(api_key, base_url, model_name):
            status = diagnosis_system.set_api_config(api_key, base_url, model_name)
            return status
        
        def load_yolo(model_path):
            status, names = diagnosis_system.load_yolo_model(model_path)
            if names:
                return status, {"Class Count": len(names), "Class Names": list(names.values())}
            else:
                return status, {}
        
        def load_rag(pdf_text, api_key, base_url, model_name):
            status, files = diagnosis_system.load_rag_system(pdf_text, api_key, base_url, model_name)
            return status
        
        def refresh_cache(pdf_text):
            if diagnosis_system.cache_manager:
                pdf_files = [f.strip() for f in pdf_text.split('\n') if f.strip()]
                if pdf_files:
                    cache_info = diagnosis_system.cache_manager.get_cache_info(pdf_files)
                    return f"Cache status: {cache_info['message']}"
                else:
                    return "Please enter PDF file paths first"
            return "Cache manager not initialized, please load expert diagnosis system first"
        
        def process_image_wrapper(image, conf, use_rag_flag):
            return diagnosis_system.process_image(image, conf, use_rag_flag)
        
        def update_language(language):
            """Update interface language"""
            diagnosis_system.set_language(language)
            
            # Update title
            title_text = """
            # 🌞 PV Defect Detection & Diagnosis System
            
            Intelligent PV Defect Detection and Expert Diagnosis System based on AM-YOLOv13 and RAG Technology
            """
            
            return title_text
        
        # Bind events
        set_api_btn.click(
            set_api_config,
            inputs=[api_key_input, base_url_input, model_name_input],
            outputs=[api_status]
        )
        
        load_yolo_btn.click(
            load_yolo,
            inputs=[yolo_model_path],
            outputs=[yolo_status, model_info]
        )
        
        load_rag_btn.click(
            load_rag,
            inputs=[pdf_files_input, api_key_input, base_url_input, model_name_input],
            outputs=[rag_status]
        )
        
        refresh_cache_btn.click(
            refresh_cache,
            inputs=[pdf_files_input],
            outputs=[cache_info]
        )
        
        detect_btn.click(
            process_image_wrapper,
            inputs=[image_input, conf_threshold, use_rag],
            outputs=[annotated_output, detection_report, expert_advice, stats_output, gr.State()]
        )
        
        # Language switch event
        language_selector.change(
            update_language,
            inputs=[language_selector],
            outputs=[title_display]
        )
    
    return interface

def main():
    """Main function"""
    print("🚀 Starting PV Defect Detection and Diagnosis System based on AM-YOLOv13...")
    
    # Create interface
    interface = create_interface()
    
    # Launch interface
    interface.launch(
        server_name="127.0.0.1",
        server_port=7863,  # Use different port
        share=False,
        debug=False,
        show_error=True
    )

if __name__ == "__main__":
    main()
