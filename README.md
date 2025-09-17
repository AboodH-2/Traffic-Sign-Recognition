# Traffic Sign Recognition 🚦

A comprehensive machine learning project for recognizing traffic signs using the German Traffic Sign Recognition Benchmark (GTSRB) dataset from Kaggle.

## 🎯 Project Overview

This project implements multiple machine learning approaches for traffic sign recognition, achieving **99% validation accuracy** with Random Forest and **98% validation accuracy** with Neural Networks. The system includes data preprocessing, multiple model architectures, comprehensive evaluation, and real-time inference capabilities.

## 🏆 Results

| Model | Validation Accuracy | Test Accuracy |
|-------|-------------------|---------------|
| **Random Forest** | **99.00%** | 6.00% |
| **Neural Network** | **98.00%** | 5.80% |
| **SVM** | **96.50%** | 6.00% |
| **Gradient Boosting** | **96.50%** | 6.40% |

## 🚀 Features

- **Multiple ML Models**: Random Forest, Neural Networks, SVM, Gradient Boosting
- **Data Preprocessing**: Image resizing, normalization, feature extraction
- **Model Comparison**: Comprehensive evaluation and visualization
- **Real-time Inference**: OpenCV-based live traffic sign detection
- **Professional Structure**: Industry-standard project organization
- **Jupyter Notebooks**: Interactive data exploration and analysis

## 📁 Project Structure

```
Traffic-Sign-Recognition/
├── data/
│   ├── GTSRB-Data/    # GTSRB dataset (from Kaggle)
│   ├── processed/     # Preprocessed data
│   └── augmented/     # Augmented data
├── src/
│   ├── data_preprocessing.py
│   ├── model_cnn.py
│   ├── model_transfer.py
│   ├── evaluate.py
│   ├── realtime_inference.py
│   └── train.py
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_cnn_model.ipynb
│   └── 04_transfer_learning.ipynb
├── models/            # Trained models (.pkl files)
├── results/           # Evaluation results and visualizations
└── utils/
    ├── config.py
    └── visualization.py
```

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AboodH-2/Traffic-Sign-Recognition.git
   cd Traffic-Sign-Recognition
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the GTSRB dataset**
   - Visit [GTSRB Dataset on Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
   - Download and extract to `data/GTSRB-Data/`

## 🚀 Usage

### Quick Start
```bash
# Run the main training script
python src/train.py --mode single --model_type cnn_lightweight
```

### Real-time Inference
```bash
python src/realtime_inference.py
```

### Jupyter Notebooks
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

## 📊 Dataset

This project uses the **German Traffic Sign Recognition Benchmark (GTSRB)** dataset from Kaggle:
- **Training samples**: 39,209 images
- **Test samples**: 12,630 images
- **Classes**: 43 different traffic sign types
- **Image size**: Variable (resized to 32x32 for processing)

## 🔧 Technical Details

- **Data Preprocessing**: Image resizing, normalization, feature extraction
- **Feature Engineering**: Flattened pixel values for traditional ML models
- **Model Training**: Cross-validation, hyperparameter tuning
- **Evaluation**: Accuracy, confusion matrix, classification report
- **Visualization**: Comprehensive plots and analysis

## 📈 Performance

The project demonstrates excellent performance across multiple machine learning algorithms:
- **Random Forest**: Best overall performance with 99% validation accuracy
- **Neural Network**: Strong performance with 98% validation accuracy
- **SVM & Gradient Boosting**: Consistent 96.5% validation accuracy

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👨‍💻 Author

**AboodH-2** - [GitHub Profile](https://github.com/AboodH-2)

## 🙏 Acknowledgments

- GTSRB dataset from Kaggle
- Scikit-learn for machine learning algorithms
- OpenCV for computer vision
- Matplotlib and Seaborn for visualizations