import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import seaborn as sns
from sklearn.feature_selection import VarianceThreshold

class DimensionalityReducer:
    def __init__(self):
        self.pca = None
        self.tsne = None
        
    def apply_pca(self, features, n_components=0.95):
        """
        Apply PCA for dimensionality reduction
        """
        if n_components < 1:
            self.pca = PCA(n_components=n_components, random_state=42)
        else:
            self.pca = PCA(n_components=int(n_components), random_state=42)
            
        features_reduced = self.pca.fit_transform(features)
        
        print(f"📊 PCA: Reduced from {features.shape[1]} to {features_reduced.shape[1]} components")
        print(f"📈 Explained variance: {np.sum(self.pca.explained_variance_ratio_):.3f}")
        
        return features_reduced
    
    def apply_tsne(self, features, n_components=2):
        """
        Apply t-SNE for visualization
        """
        # Use subset for t-SNE (it's computationally expensive)
        if features.shape[0] > 1000:
            indices = np.random.choice(features.shape[0], 1000, replace=False)
            features_subset = features[indices]
        else:
            features_subset = features
            
        self.tsne = TSNE(n_components=n_components, random_state=42)
        features_tsne = self.tsne.fit_transform(features_subset)
        return features_tsne
    
    def remove_low_variance_features(self, features, threshold=0.01):
        """
        Remove low-variance features
        """
        selector = VarianceThreshold(threshold=threshold)
        features_reduced = selector.fit_transform(features)
        
        print(f"🎯 Removed low-variance features: {features.shape[1]} → {features_reduced.shape[1]}")
        return features_reduced
    
    def visualize_reduction(self, features_reduced, labels, title="Dimensionality Reduction"):
        """
        Visualize reduced features
        """
        plt.figure(figsize=(10, 8))
        
        if features_reduced.shape[1] >= 2:
            scatter = plt.scatter(features_reduced[:, 0], features_reduced[:, 1], 
                                c=labels, cmap='tab10', alpha=0.7, s=50)
            plt.colorbar(scatter)
            plt.title(f'{title} Visualization')
            plt.xlabel('Component 1')
            plt.ylabel('Component 2')
        
        plt.tight_layout()
        plt.savefig(f'{title.lower().replace(" ", "_")}.png')
        plt.show()

def analyze_feature_importance(model, class_names):
    """
    Analyze feature importance from the model
    """
    # Get the weights from the final dense layer
    final_layer_weights = model.layers[-1].get_weights()[0]
    
    # Calculate feature importance (mean absolute weight for each class)
    feature_importance = np.mean(np.abs(final_layer_weights), axis=0)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=class_names, y=feature_importance)
    plt.title('Feature Importance by Animal Class')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    plt.show()
    
    return feature_importance