import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def rgb_to_hex(rgb):
    """Converts RGB tuple to hex string."""
    return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))

def extract_palette(image_path, n_colors=6):
    """
    Extracts dominant colors from an image using K-Means clustering.
    
    Args:
        image_path (str): Path to the image file.
        n_colors (int): Number of dominant colors to extract.
        
    Returns:
        tuple: (list of RGB tuples, list of percentages) sorted by dominance.
    """
    # Load and resize image for speed
    img = Image.open(image_path)
    img = img.convert('RGB')
    img = img.resize((150, 150))
    
    # Convert image to numpy array and reshape
    img_data = np.array(img)
    pixels = img_data.reshape(-1, 3)
    
    # Run K-Means clustering
    kmeans = KMeans(n_clusters=n_colors, n_init=10, random_state=42)
    kmeans.fit(pixels)
    
    # Get labels and colors
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_
    
    # Calculate percentages
    counts = np.bincount(labels)
    percentages = counts / len(pixels)
    
    # Sort by dominance
    indices = np.argsort(percentages)[::-1]
    sorted_colors = [tuple(centers[i].astype(int)) for i in indices]
    sorted_percentages = percentages[indices].tolist()
    
    return sorted_colors, sorted_percentages

def visualize_palette(colors, percentages, output_path='palette_output.png'):
    """
    Creates a horizontal color strip visualization of the palette.
    
    Args:
        colors (list): List of RGB tuples.
        percentages (list): List of percentages for each color.
        output_path (str): Path to save the visualization.
    """
    fig, ax = plt.subplots(figsize=(12, 3))
    
    start_x = 0
    for color, pct in zip(colors, percentages):
        # Normalize RGB for matplotlib
        norm_color = [c / 255.0 for c in color]
        rect = patches.Rectangle((start_x, 0), pct, 1, facecolor=norm_color)
        ax.add_patch(rect)
        
        # Add labels
        hex_code = rgb_to_hex(color)
        text_color = 'white' if np.mean(norm_color) < 0.5 else 'black'
        
        # Center text in the rectangle
        text_x = start_x + pct / 2
        ax.text(text_x, 0.5, f"{hex_code}\n{pct*100:.1f}%", 
                color=text_color, ha='center', va='center', fontweight='bold', fontsize=10)
        
        start_x += pct
        
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"Palette visualization saved to {output_path}")

if __name__ == "__main__":
    # Example usage (commented out until a real image is provided)
    # colors, percentages = extract_palette('example.jpg', n_colors=6)
    # visualize_palette(colors, percentages)
    pass
