"""
Fashion Recommendation System - Streamlit Web App
A web interface for the AI-powered fashion recommendation system
"""

import streamlit as st
import os
import pickle
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity
import random

# Page configuration
st.set_page_config(
    page_title="Fashionista - AI Fashion Recommender",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Main branding colors - Teal/Mint inspired */
    .main-header {
        font-size: 4rem;
        color: #5DADE2;
        text-align: center;
        margin-bottom: 0.5rem;
        font-weight: 300;
        letter-spacing: 8px;
        text-transform: uppercase;
        font-family: 'Helvetica Neue', Arial, sans-serif;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #95A5A6;
        text-align: center;
        margin-bottom: 3rem;
        font-weight: 300;
        letter-spacing: 2px;
    }
    
    /* Clean flat-lay aesthetic */
    .stApp {
        background-color: #F8F9FA;
    }
    
    /* Image styling */
    .stImage {
        border-radius: 12px;
        box-shadow: 0 8px 16px rgba(0, 0, 0, 0.08);
        transition: transform 0.3s ease;
    }
    .stImage:hover {
        transform: scale(1.02);
    }
    
    /* Button styling */
    .stButton>button {
        background: linear-gradient(135deg, #5DADE2 0%, #48C9B0 100%);
        color: white;
        border: none;
        border-radius: 25px;
        padding: 15px 40px;
        font-size: 1.1rem;
        font-weight: 500;
        letter-spacing: 1px;
        text-transform: uppercase;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(93, 173, 226, 0.3);
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(93, 173, 226, 0.4);
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #34495E 0%, #2C3E50 100%);
        padding: 2rem 1rem;
    }
    [data-testid="stSidebar"] * {
        color: #ECF0F1 !important;
    }
    
    /* Radio buttons - clean look */
    .stRadio > label {
        font-size: 1.1rem;
        font-weight: 400;
        color: #ECF0F1;
    }
    
    /* Success/Info boxes */
    .stSuccess, .stInfo {
        background-color: #E8F8F5;
        border-left: 4px solid #48C9B0;
        border-radius: 8px;
        padding: 1rem;
    }
    
    /* Recommendation cards */
    .recommendation-score {
        background: linear-gradient(135deg, #F8F9FA 0%, #E8F8F5 100%);
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 500;
        display: inline-block;
        margin-top: 8px;
        color: #2C3E50;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
    }
    
    /* Section headers */
    h3 {
        color: #2C3E50;
        font-weight: 400;
        letter-spacing: 1px;
        border-bottom: 2px solid #5DADE2;
        padding-bottom: 10px;
        margin-top: 2rem;
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: white;
        border: 2px dashed #5DADE2;
        border-radius: 15px;
        padding: 2rem;
        text-align: center;
    }
    
    /* Metrics and stats */
    [data-testid="stMetricValue"] {
        color: #5DADE2;
        font-size: 2rem;
    }
</style>
""", unsafe_allow_html=True)


class FashionRecommender:
    """Fashion recommendation system based on visual feature similarity"""
    
    def __init__(self, features_dict, image_to_cluster, feature_matrix, image_names):
        self.features_dict = features_dict
        self.image_to_cluster = image_to_cluster
        self.feature_matrix = feature_matrix
        self.image_names = np.array(image_names)
        self.similarity_matrix = None
    
    def compute_similarity_matrix(self):
        """Compute similarity matrix (cosine similarity)"""
        if self.similarity_matrix is None:
            self.similarity_matrix = cosine_similarity(self.feature_matrix)
    
    def get_compatible_items(self, query_item, target_cluster=None, top_k=5, diversity_weight=0.3):
        """Recommend compatible items for a query item"""
        if query_item not in self.features_dict:
            return []
        
        if self.similarity_matrix is None:
            self.compute_similarity_matrix()
        
        query_idx = list(self.features_dict.keys()).index(query_item)
        query_cluster = self.image_to_cluster[query_item]
        similarities = self.similarity_matrix[query_idx]
        
        candidates = []
        for idx, img_name in enumerate(self.image_names):
            img_cluster = self.image_to_cluster[img_name]
            
            if target_cluster is not None:
                if img_cluster != target_cluster:
                    continue
            else:
                if img_cluster == query_cluster:
                    continue
            
            candidates.append((idx, img_name, similarities[idx]))
        
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        diverse_candidates = []
        pool = candidates[:min(top_k * 3, len(candidates))]
        
        while len(diverse_candidates) < top_k and pool:
            best_idx = 0
            diverse_candidates.append(pool[best_idx])
            pool.pop(best_idx)
            
            if diversity_weight > 0 and pool:
                selected_features = [self.features_dict[c[1]] for c in diverse_candidates]
                for i, (idx, name, sim) in enumerate(pool):
                    feat = self.features_dict[name]
                    min_dist = min([np.linalg.norm(feat - sf) for sf in selected_features])
                    diversity_bonus = diversity_weight * min_dist / 100
                    pool[i] = (idx, name, sim + diversity_bonus)
                pool.sort(key=lambda x: x[2], reverse=True)
        
        return [(name, score) for _, name, score in diverse_candidates]
    
    def recommend_outfit(self, query_item, top_k=3):
        """Recommend a complete outfit"""
        query_cluster = self.image_to_cluster[query_item]
        all_clusters = set(self.image_to_cluster.values())
        other_clusters = [c for c in all_clusters if c != query_cluster]
        
        outfit = {'query': query_item, 'query_cluster': query_cluster}
        
        for cluster_id in other_clusters[:min(3, len(other_clusters))]:
            recommendations = self.get_compatible_items(
                query_item, 
                target_cluster=cluster_id, 
                top_k=top_k
            )
            outfit[f'cluster_{cluster_id}_recommendations'] = recommendations
        
        return outfit


@st.cache_resource
def load_model_and_data():
    """Load pre-trained model and cached data"""
    data_dir = "data/clothes"
    features_path = 'data/features.pkl'
    clusters_path = 'data/clusters.pkl'
    
    # Check if required files exist
    if not os.path.exists(features_path):
        st.error("❌ Features file not found! Please run the notebook first to extract features.")
        return None, None, None, None, None
    
    if not os.path.exists(clusters_path):
        st.error("❌ Clusters file not found! Please run the notebook first to create clusters.")
        return None, None, None, None, None
    
    # Load ResNet50 model for feature extraction
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = models.resnet50(pretrained=True)
    model = nn.Sequential(*list(model.children())[:-1])  # Remove final classification layer
    model = model.to(device)
    model.eval()
    
    # Define image preprocessing pipeline
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Load features
    with open(features_path, 'rb') as f:
        features_dict = pickle.load(f)
    
    # Load clusters
    with open(clusters_path, 'rb') as f:
        cluster_data = pickle.load(f)
        image_to_cluster = cluster_data['image_to_cluster']
    
    # Prepare feature matrix
    feature_matrix = np.array([features_dict[img] for img in features_dict.keys()])
    image_names = list(features_dict.keys())
    
    return features_dict, image_to_cluster, feature_matrix, image_names, data_dir, model, transform, device


def extract_features_from_uploaded(image, model, transform, device):
    """Extract features from an uploaded image"""
    try:
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply transformations
        img_tensor = transform(image).unsqueeze(0).to(device)
        
        # Extract features
        with torch.no_grad():
            features = model(img_tensor)
        
        # Flatten to 1D vector
        features = features.squeeze().cpu().numpy()
        return features
    except Exception as e:
        st.error(f"Error extracting features: {e}")
        return None


def main():
    # Header with new branding
    st.markdown('<h1 class="main-header">F A S H I O N I S T A</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Wardrobe • Outfits • Styling</p>', unsafe_allow_html=True)
    
    # Load data
    with st.spinner("🔄 Loading your fashion collection..."):
        data = load_model_and_data()
        
        if data[0] is None:
            st.stop()
        
        features_dict, image_to_cluster, feature_matrix, image_names, data_dir, model, transform, device = data
        
        # Initialize recommender
        recommender = FashionRecommender(features_dict, image_to_cluster, feature_matrix, image_names)
    
    # Clean success message
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.success("✨ Ready to style your wardrobe")
    
    # Sidebar with updated styling
    st.sidebar.markdown("### 🎨 STYLING OPTIONS")
    st.sidebar.markdown("")  # Spacing
    
    mode = st.sidebar.radio(
        "SELECT MODE",
        ["🔀 Browse Collection", "🔍 Search Item", "� Upload Image"],
        label_visibility="collapsed"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 PREFERENCES")
    
    num_recommendations = st.sidebar.slider(
        "Recommendations per category",
        min_value=1,
        max_value=10,
        value=5,
        help="Number of items to show per category"
    )
    
    diversity = st.sidebar.slider(
        "Style diversity",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="0 = Similar looks | 1 = More variety"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <div style='text-align: center; padding: 20px; background: rgba(255,255,255,0.1); border-radius: 10px;'>
        <p style='font-size: 0.9rem; line-height: 1.6;'>
            ✨ <b>AI-Powered Styling</b><br>
            Upload or browse items to discover<br>
            perfectly matched outfit combinations
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Main content
    query_item = None
    
    if mode == "🔀 Browse Collection":
        st.markdown("### 🔀 Discover Your Style")
        st.markdown("") # Spacing
        
        col1, col2, col3 = st.columns([1, 1.5, 1])
        
        with col2:
            if st.button("✨ Show Me Something New", use_container_width=True, type="primary"):
                query_item = random.choice(image_names)
                st.session_state.query_item = query_item
        
        if 'query_item' in st.session_state:
            query_item = st.session_state.query_item
    
    elif mode == "🔍 Search Item":
        st.markdown("### 🔍 Find Specific Item")
        st.markdown("")  # Spacing
        
        # Show some example names
        col1, col2 = st.columns([3, 1])
        with col1:
            search_name = st.text_input(
                "Enter item name",
                placeholder="e.g., 10000.jpg",
                label_visibility="collapsed"
            )
        
        with col2:
            if st.button("🔍 Search", use_container_width=True):
                if search_name:
                    if search_name in image_names:
                        query_item = search_name
                    else:
                        st.warning(f"⚠️ Item '{search_name}' not found")
        
        # Show examples
        if not search_name:
            st.caption(f"💡 Try: {', '.join(random.sample(image_names, min(5, len(image_names))))}")
    
    elif mode == "� Upload Image":
        st.markdown("### � Upload Your Fashion Item")
        st.markdown("")  # Spacing
        
        col1, col2, col3 = st.columns([1, 3, 1])
        with col2:
            st.markdown("""
            <div style='text-align: center; padding: 20px; background: white; border-radius: 15px; margin-bottom: 20px;'>
                <p style='color: #5DADE2; font-size: 1.1rem; margin-bottom: 10px;'>
                    � Upload a photo of any fashion item
                </p>
                <p style='color: #95A5A6; font-size: 0.9rem;'>
                    Get AI-powered outfit recommendations instantly
                </p>
            </div>
            """, unsafe_allow_html=True)
            
            uploaded_file = st.file_uploader(
                "Choose image",
                type=['jpg', 'jpeg', 'png'],
                help="Upload a clear photo of a fashion item",
                label_visibility="collapsed"
            )
        
        if uploaded_file is not None:
            # Display uploaded image in a nice layout
            uploaded_image = Image.open(uploaded_file)
            
            # Resize uploaded image with high quality for display if it's small
            display_image = uploaded_image.copy()
            if display_image.size[0] < 100:  # If width is less than 300px
                # Use LANCZOS for high-quality upscaling
                new_width = 1500
                new_height = int(display_image.size[1] * (new_width / display_image.size[0]))
                display_image = display_image.resize((new_width, new_height), Image.Resampling.LANCZOS)
            
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                st.image(display_image, caption="Your Uploaded Item")
            
            # Extract features with progress
            with st.spinner("🤖 Analyzing your item..."):
                uploaded_features = extract_features_from_uploaded(uploaded_image, model, transform, device)
            
            if uploaded_features is not None:
                # Find the most similar cluster
                similarities_to_clusters = []
                all_clusters = set(image_to_cluster.values())
                
                for cluster_id in all_clusters:
                    cluster_images = [img for img in image_names if image_to_cluster[img] == cluster_id]
                    cluster_features = [features_dict[img] for img in cluster_images[:100]]
                    cluster_avg_similarity = np.mean([
                        cosine_similarity([uploaded_features], [feat])[0][0] 
                        for feat in cluster_features
                    ])
                    similarities_to_clusters.append((cluster_id, cluster_avg_similarity))
                
                uploaded_cluster = max(similarities_to_clusters, key=lambda x: x[1])[0]
                
                # Success message with style
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    st.markdown(f"""
                    <div style='text-align: center; padding: 15px; background: #E8F8F5; border-radius: 10px; margin: 20px 0;'>
                        <p style='color: #48C9B0; font-size: 1rem; margin: 0;'>
                            ✨ Category: <b>Style {uploaded_cluster}</b>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Find most similar item
                similarities = cosine_similarity([uploaded_features], feature_matrix)[0]
                same_cluster_indices = [i for i, img in enumerate(image_names) 
                                       if image_to_cluster[img] == uploaded_cluster]
                same_cluster_sims = [(i, similarities[i]) for i in same_cluster_indices]
                same_cluster_sims.sort(key=lambda x: x[1], reverse=True)
                
                if same_cluster_sims:
                    most_similar_idx = same_cluster_sims[0][0]
                    query_item = image_names[most_similar_idx]
                    
                    st.markdown("---")
                    st.markdown("### 🎯 Most Similar Item")
                    col1, col2, col3 = st.columns([1, 2, 1])
                    with col2:
                        similar_img = Image.open(os.path.join(data_dir, query_item))
                        match_score = same_cluster_sims[0][1]
                        
                        # Upscale if small
                        if similar_img.size[0] < 300:
                            new_width = 300
                            new_height = int(similar_img.size[1] * (new_width / similar_img.size[0]))
                            similar_img = similar_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                        
                        st.image(similar_img, caption=f"{query_item}")
                        st.markdown(f"""
                        <div style='text-align: center;'>
                            <span class='recommendation-score'>Match: {match_score:.1%}</span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.warning("Could not find similar items.")
                    query_item = None
            else:
                st.error("Failed to process image. Please try another.")
                query_item = None
        else:
            query_item = None
    
    # Display recommendations
    if query_item:
        st.markdown("---")
        st.markdown("")
        
        # Display query image in clean layout
        st.markdown("### 🎯 Your Selected Item")
        st.markdown("")
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            query_img_path = os.path.join(data_dir, query_item)
            if os.path.exists(query_img_path):
                query_img = Image.open(query_img_path)
                
                # Upscale if small for better display
                if query_img.size[0] < 300:
                    new_width = 300
                    new_height = int(query_img.size[1] * (new_width / query_img.size[0]))
                    query_img = query_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                
                st.image(query_img)
                
                # Clean category display
                st.markdown(f"""
                <div style='text-align: center; margin-top: 15px;'>
                    <span class='recommendation-score'>Category {image_to_cluster[query_item]}</span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.error("Image not found")
                st.stop()
        
        # Get recommendations with nice spinner
        with st.spinner("✨ Curating your perfect outfit..."):
            recommender.compute_similarity_matrix()
            outfit = recommender.recommend_outfit(query_item, top_k=num_recommendations)
        
        st.markdown("---")
        st.markdown("### � Perfectly Matched Items")
        st.markdown("")
        
        # Display recommendations by cluster in a grid
        other_clusters = [k for k in outfit.keys() if k.startswith('cluster_')]
        
        for cluster_key in sorted(other_clusters):
            cluster_id = cluster_key.split('_')[1]
            recommendations = outfit[cluster_key]
            
            if recommendations:
                st.markdown(f"""
                <div style='background: linear-gradient(135deg, #5DADE2 0%, #48C9B0 100%); 
                            padding: 10px 20px; border-radius: 25px; display: inline-block; margin-bottom: 20px;'>
                    <span style='color: white; font-weight: 500; letter-spacing: 1px;'>
                        CATEGORY {cluster_id}
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
                # Create grid layout
                cols = st.columns(min(num_recommendations, len(recommendations)))
                
                for idx, (rec_name, score) in enumerate(recommendations):
                    with cols[idx]:
                        rec_img_path = os.path.join(data_dir, rec_name)
                        if os.path.exists(rec_img_path):
                            rec_img = Image.open(rec_img_path)
                            
                            # Upscale for better display in grid
                            if rec_img.size[0] < 200:
                                new_width = 200
                                new_height = int(rec_img.size[1] * (new_width / rec_img.size[0]))
                                rec_img = rec_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
                            
                            st.image(rec_img)
                            st.markdown(f"""
                            <div style='text-align: center; margin-top: 8px;'>
                                <span class='recommendation-score'>{score:.0%} Match</span>
                            </div>
                            """, unsafe_allow_html=True)
                
                st.markdown("")  # Spacing
        
        st.markdown("---")
        
        # Action buttons with better styling
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if st.button("🔄 New Look", use_container_width=True):
                st.session_state.query_item = random.choice(image_names)
                st.rerun()
        
        with col2:
            if st.button("💾 Save Outfit", use_container_width=True):
                st.success("✅ Outfit saved to your collection")
        
        with col3:
            if st.button("📤 Share Look", use_container_width=True):
                st.info("📤 Share feature coming soon")
        
        with col4:
            if st.button("🎨 Try-On", use_container_width=True):
                st.info("🎨 Virtual try-on coming soon")
    
    # Footer with modern styling
    st.markdown("")
    st.markdown("")
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 30px 0; color: #95A5A6;'>
        <p style='font-size: 0.9rem; letter-spacing: 1px; margin-bottom: 10px;'>
            F A S H I O N I S T A
        </p>
        <p style='font-size: 0.8rem;'>
            AI-Powered Fashion • ResNet50 Deep Learning • K-Means Clustering
        </p>
        <p style='font-size: 0.75rem; color: #BDC3C7; margin-top: 15px;'>
            Fashion Recommendation System | © 2025
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
