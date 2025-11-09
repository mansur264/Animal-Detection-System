import os
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import config
from src.data_preprocessing import get_class_distribution

def explore_data():
    print("🔍 Exploring Animal Dataset...")
    
    class_distribution = get_class_distribution()
    print("\n📊 Class Distribution:")
    total_images = 0
    for animal, count in class_distribution.items():
        print(f"   {animal}: {count} images")
        total_images += count
    
    print(f"\n📈 Total images: {total_images}")
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=list(class_distribution.keys()), y=list(class_distribution.values()))
    plt.title('Number of Images per Animal Class')
    plt.xlabel('Animal Classes')
    plt.ylabel('Number of Images')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('class_distribution.png')
    plt.show()
    
    return class_distribution

if __name__ == "__main__":
    explore_data()