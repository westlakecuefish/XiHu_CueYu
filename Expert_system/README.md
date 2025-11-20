# PV Defect Detection and Expert Diagnosis System

An intelligent photovoltaic (PV) defect detection and expert diagnosis system based on AM-YOLOv13 and RAG (Retrieval-Augmented Generation) technology. This system combines computer vision for defect detection with large language models for professional diagnosis and maintenance recommendations.

## 🌟 Features

- **High-Precision Detection**: Uses AM-YOLOv13 model for accurate PV defect detection
- **Expert Diagnosis**: RAG-enhanced LLM provides professional diagnosis based on technical documents
- **Interactive Interface**: User-friendly Gradio web interface for easy operation
- **Smart Caching**: Automatic vector database cache management to avoid redundant processing
- **Multi-Dimensional Analysis**: Comprehensive analysis from technical, safety, and economic perspectives
- **Real-time Processing**: Fast detection and diagnosis workflow

## 📋 Supported Defect Types

- **Crack**: Crack defects in PV modules
- **Grid**: Grid line defects
- **Spot**: Hot spot defects

## 🏗️ System Architecture

```
┌─────────────────┐
│  Gradio UI      │  ← User Interface
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼───┐ ┌──▼──────┐
│ YOLO  │ │   RAG   │
│ Model │ │ System  │
└───┬───┘ └──┬──────┘
    │        │
    │    ┌───▼──────┐
    │    │   LLM    │
    │    │  API     │
    │    └──────────┘
    │
┌───▼───────────────┐
│ Detection Results │
│ + Diagnosis       │
└───────────────────┘
```

## 📦 Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for YOLO inference)

### Step 1: Install Dependencies

```bash
pip install gradio
pip install ultralytics
pip install openai
pip install langchain
pip install langchain-community
pip install langchain-openai
pip install chromadb
pip install PyPDF2
pip install networkx
pip install opencv-python
pip install numpy
```

Or install from requirements file (if available):

```bash
pip install -r requirements.txt
```

### Step 2: Prepare YOLO Model

Place your trained AM-YOLOv13 model file (e.g., `best.pt`) in an accessible location.

### Step 3: Prepare Knowledge Base (Optional)

Prepare PDF files containing PV technical documentation for the RAG system. These will be used to enhance the diagnosis quality.

## 🚀 Quick Start

### 1. Launch the System

```bash
cd Expert_system
python gradio_diagnosis.py
```

The system will start a web interface at `http://127.0.0.1:7863`

### 2. System Initialization

1. **Set API Configuration**
   - Go to "System Management" tab
   - Enter your API key
   - Enter API base URL (e.g., `https://your-api-url/v1/`)
   - Enter model name (e.g., `gpt-5-pro`)
   - Click "Set API Configuration"

2. **Load YOLO Model**
   - Enter the path to your YOLO model file (e.g., `best.pt`)
   - Click "Load AM-YOLO Model"

3. **Load Expert Diagnosis System** (Optional)
   - Enter PDF file paths (one per line) containing technical documentation
   - Click "Load Expert Diagnosis System"
   - First run will build the vector database cache

### 3. Defect Detection and Diagnosis

1. Go to "Defect Detection & Diagnosis" tab
2. Upload a PV image
3. Adjust confidence threshold (recommended: 0.5)
4. Enable/disable expert diagnosis system
5. Click "Start Detection"

### 4. View Results

- **Detection Results Image**: Annotated image showing detected defects
- **Detection Report**: Detailed statistics of detected defects
- **Expert Diagnosis Recommendations**: Professional analysis including:
  - Defect type analysis
  - Root cause analysis
  - Maintenance recommendations
  - Preventive measures
  - Safety considerations
  - Economic analysis
- **Statistics**: JSON format statistics

## 📁 Project Structure

```
Expert_system/
├── gradio_diagnosis.py          # Main Gradio interface
├── PV_Fault_Diagnosis_RAG.py    # RAG-enhanced diagnosis system
├── RAG.py                       # RAG retrieval implementation
├── LLM.py                       # LLM API integration
├── cache_manager.py             # Vector database cache management
├── test_best.py                 # YOLO detection utilities
├── graph_rag.py                 # Graph-based RAG (optional)
└── README.md                    # This file
```

## ⚙️ Configuration

### API Configuration

The system requires API configuration for LLM access:

- **API Key**: Your LLM API key
- **Base URL**: Your LLM API endpoint (e.g., `https://api.example.com/v1/`)
- **Model Name**: Model identifier (e.g., `gpt-5-pro`, `gpt-4.1-nano`)

### YOLO Model

- Model format: `.pt` (PyTorch)
- Recommended: AM-YOLOv13 trained on PV defect dataset
- Input size: 640x640 (default)

### Knowledge Base

- Format: PDF files
- Content: PV technical documentation, maintenance manuals, etc.
- Storage: Vector database cache in `chroma_db/` directory

## 🔧 Advanced Usage

### Cache Management

The system automatically manages vector database cache:

- Cache location: `chroma_db/` directory
- Cache is built on first run with new PDF files
- Cache is reused for subsequent runs
- Use "Refresh Cache Status" to check cache information

### Batch Processing

For batch image processing, use `test_best.py`:

```python
from test_best import detect_batch_images
from ultralytics import YOLO

model = YOLO("best.pt")
results = detect_batch_images(model, "path/to/images/", conf_threshold=0.5)
```

### Custom RAG Configuration

Modify RAG parameters in `RAG.py`:

```python
# Adjust chunk size and overlap
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,      # Adjust as needed
    chunk_overlap=200     # Adjust as needed
)

# Adjust retrieval count
retriever = db.as_retriever(search_kwargs={"k": 5})  # Adjust k value
```

## 📝 API Reference

### PVFaultDiagnosisRAG Class

```python
from PV_Fault_Diagnosis_RAG import PVFaultDiagnosisRAG

# Initialize
diagnosis_system = PVFaultDiagnosisRAG(
    pdf_files=["path/to/file1.pdf", "path/to/file2.pdf"],
    api_key="your-api-key",
    base_url="https://your-api-url/v1/"
)

# Single diagnosis
result = diagnosis_system.diagnose_with_rag(
    query="PV components have hot spot faults, how should they be repaired?",
    use_rag=True,
    model="gpt-5-pro"
)

# Batch diagnosis
results = diagnosis_system.diagnose_batch(
    queries=["query1", "query2"],
    use_rag=True,
    model="gpt-5-pro"
)
```

### RAG Functions

```python
from RAG import create_rag_from_multiple_files

context = create_rag_from_multiple_files(
    file_paths=["file1.pdf", "file2.pdf"],
    query="Your question here",
    api_key="your-api-key",
    base_url="https://your-api-url/v1/"
)
```

## ⚠️ Notes

1. **Image Quality**: Ensure images are clear with sufficient lighting for best detection results
2. **High Resolution**: Recommend using high-resolution images
3. **PDF Knowledge Base**: Expert diagnosis system requires valid PDF knowledge base files
4. **First Run**: First run may take longer to build vector database cache
5. **API Costs**: LLM API calls may incur costs depending on your provider
6. **Diagnosis Results**: Expert diagnosis results are based on technical documents, for reference only

## 🐛 Troubleshooting

### Model Loading Failed
- Check if model file path is correct
- Ensure model file format is `.pt`
- Verify file permissions

### API Errors
- Verify API key and base URL are correct
- Check network connectivity
- Ensure API endpoint is accessible

### RAG System Not Working
- Verify PDF files exist and are valid
- Check API configuration is set
- Review error messages in console

### Cache Issues
- Delete `chroma_db/` directory to rebuild cache
- Check disk space availability
- Verify PDF files haven't changed

## 📄 License

Please refer to the main project license.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📧 Contact

For questions or support, please open an issue in the repository.

## 🙏 Acknowledgments

- AM-YOLOv13 for defect detection
- LangChain for RAG implementation
- Gradio for web interface
- Ultralytics for YOLO framework

---

**Last Updated**: 2024

