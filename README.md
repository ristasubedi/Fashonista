# Fashionista - AI Fashion Recommendation System 👗

An AI-powered fashion recommendation system that suggests compatible clothing items based on visual similarity using deep learning.

## 🌟 Features

- **AI-Powered Recommendations**: Uses ResNet50 deep learning model to analyze fashion items
- **Visual Similarity Matching**: Recommends items from different categories that go well together
- **Interactive Web Interface**: Easy-to-use Streamlit web application
- **Smart Clustering**: Automatically categorizes fashion items using K-means clustering
- **Diversity Control**: Adjustable diversity slider for varied recommendations

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- pip package manager

### Installation

1. **Clone or navigate to the project directory**:
   ```bash
   cd /Users/ujjwaladhikari/Desktop/Fashonista
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure you have the required data files**:
   - `data/features.pkl` - Pre-computed image features
   - `data/clusters.pkl` - Clustering results
   - `data/clothes/` - Fashion images directory
   
   If these don't exist, run the Jupyter notebook first: `notebooks/data_exploration.ipynb`

### Running the Web App

```bash
streamlit run app.py
```

The app will automatically open in your default browser at `http://localhost:8501`

## 📊 How It Works

1. **Feature Extraction**: Uses ResNet50 (pre-trained on ImageNet) to extract 2048-dimensional visual features from each fashion item

2. **Clustering**: K-means clustering groups similar items into categories (tops, bottoms, shoes, accessories)

3. **Similarity Matching**: Cosine similarity measures how well items match based on visual features (colors, patterns, styles)

4. **Recommendation**: Given a fashion item, the system recommends compatible items from different categories

## 🎯 Using the Web Interface

### Modes:

1. **🎲 Random Item**: 
   - Click "Get Random Item" to select a random fashion item
   - Perfect for discovering new outfit combinations

2. **🔍 Search by Image Name**: 
   - Enter an image filename (e.g., `10000.jpg`)
   - Get recommendations for that specific item

3. **📁 Upload Image** *(Coming Soon)*:
   - Upload your own fashion images
   - Get AI-powered recommendations

### Settings:

- **Number of Recommendations**: Control how many items to show per category (1-10)
- **Diversity Level**: Adjust recommendation variety (0.0-1.0)
  - Lower values: More similar items
  - Higher values: More diverse selections

## 📁 Project Structure

```
Fashonista/
├── app.py                          # Streamlit web application
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── data/
│   ├── clothes/                    # Fashion images (44,441+ images)
│   ├── features.pkl                # Pre-computed ResNet50 features
│   └── clusters.pkl                # Clustering results
└── notebooks/
    └── data_exploration.ipynb      # Jupyter notebook for model training
```

## 🛠️ Technical Details

### Model Architecture:
- **Feature Extractor**: ResNet50 (ImageNet pre-trained)
- **Feature Dimension**: 2048-dim vectors
- **Clustering**: K-means (k=4 clusters)
- **Similarity Metric**: Cosine similarity
- **Diversity**: Distance-based re-ranking

### Dataset:
- **Size**: 44,441 fashion images
- **Format**: JPG images
- **Categories**: Automatically clustered into 4 groups

## 🚀 Future Improvements

- [ ] Upload custom images for recommendations
- [ ] Color harmony rules (complementary/analogous colors)
- [ ] User feedback and preference learning
- [ ] Seasonal and occasion-based filtering
- [ ] Style embeddings with Siamese networks
- [ ] Save and share outfit combinations
- [ ] Multi-user support with saved preferences

## 📝 Development

### Running the Notebook

To retrain the model or extract features:

```bash
jupyter notebook notebooks/data_exploration.ipynb
```

Key cells:
- **Feature Extraction**: Cell 18 (takes 15-30 minutes)
- **Clustering**: Cell 20
- **Recommendation Model**: Cell 23

### Quick Load (After First Run)

Use Cell 16 ("Option A") to load pre-computed features instantly instead of re-running feature extraction.

## 🤝 Contributing

Contributions are welcome! Some areas to improve:
- Better clustering algorithms
- Color-based matching
- Texture analysis
- User interface enhancements
- Performance optimizations

## 📄 License

This project is for educational purposes.

## 👨‍💻 Author

Created with ❤️ by Ujjwal Adhikari

## 🙏 Acknowledgments

- ResNet50 model from PyTorch/torchvision
- Streamlit for the web framework
- scikit-learn for clustering algorithms

---

**Enjoy building your perfect outfits with Fashionista!** 👗✨
