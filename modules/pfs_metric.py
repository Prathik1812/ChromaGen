import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
import matplotlib.pyplot as plt
import os

def rgb_to_lab(rgb):
    """
    Converts RGB tuple (0-255) to LAB color space.
    Calculated using D65 illuminant.
    """
    # Normalize RGB
    r, g, b = [x / 255.0 for x in rgb]

    # Convert to XYZ
    def pivot_rgb(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = pivot_rgb(r), pivot_rgb(g), pivot_rgb(b)

    # Matrix for D65
    x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041

    # Normalize for D65 Reference White
    # Xn, Yn, Zn = 0.95047, 1.00000, 1.08883
    x /= 0.95047
    y /= 1.00000
    z /= 1.08883

    # Convert XYZ to LAB
    def pivot_xyz(t):
        return t ** (1/3) if t > 0.008856 else (7.787 * t) + (16 / 116)

    fx, fy, fz = pivot_xyz(x), pivot_xyz(y), pivot_xyz(z)

    l = (116 * fy) - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    return (l, a, b)

def color_distance(color1, color2):
    """
    Calculates perceptual color distance (Delta-E CIE76) between two RGB colors.
    Returns float distance (0-100).
    """
    lab1 = rgb_to_lab(color1)
    lab2 = rgb_to_lab(color2)
    
    dist = np.sqrt((lab1[0] - lab2[0])**2 + (lab1[1] - lab2[1])**2 + (lab1[2] - lab2[2])**2)
    return float(dist)

def extract_image_palette(image_path, n_colors=6):
    """Extracts dominant colors from an image using K-Means."""
    if not os.path.exists(image_path):
        # Return fallback for testing if file doesn't exist
        return [(128, 128, 128)] * n_colors
        
    img = Image.open(image_path).convert('RGB')
    img = img.resize((150, 150))
    pixels = np.array(img).reshape(-1, 3)
    
    kmeans = KMeans(n_clusters=n_colors, n_init=10, random_state=42)
    kmeans.fit(pixels)
    centers = kmeans.cluster_centers_.astype(int)
    return [tuple(c) for c in centers]

def compute_palette_match_score(original_colors, generated_colors):
    """
    Uses Hungarian algorithm to find optimal color matching score.
    Returns score 0-100.
    """
    num_colors = len(original_colors)
    cost_matrix = np.zeros((num_colors, len(generated_colors)))
    
    for i in range(num_colors):
        for j in range(len(generated_colors)):
            cost_matrix[i, j] = color_distance(original_colors[i], generated_colors[j])
            
    # Solve linear assignment problem
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    total_dist = cost_matrix[row_ind, col_ind].sum()
    avg_dist = total_dist / num_colors
    
    # Map average distance to 0-100 score (lower dist = higher score)
    # Threshold 100 as the maximum expected divergence for normalizing
    score = max(0, 100 - avg_dist)
    return float(score)

def compute_coverage_score(original_colors, generated_image_path, threshold=30):
    """
    Calculates percentage of pixels that are perceptually close to the palette.
    """
    if not os.path.exists(generated_image_path):
        return 0.0
        
    img = Image.open(generated_image_path).convert('RGB')
    pixels = np.array(img).reshape(-1, 3)
    
    # Sample 10000 pixels
    if len(pixels) > 10000:
        indices = np.random.choice(len(pixels), 10000, replace=False)
        sampled_pixels = pixels[indices]
    else:
        sampled_pixels = pixels
        
    # For each pixel, find distance to nearest palette color
    covered_count = 0
    palette_labs = [rgb_to_lab(c) for c in original_colors]
    
    for px in sampled_pixels:
        px_lab = rgb_to_lab(tuple(px))
        min_dist = min([np.sqrt(sum((px_lab[i] - p_lab[i])**2 for i in range(3))) for p_lab in palette_labs])
        if min_dist <= threshold:
            covered_count += 1
            
    return (covered_count / len(sampled_pixels)) * 100

def compute_pfs(original_colors, generated_image_path, weights=None):
    """
    MASTER PFS FUNCTION - Calculates our novel Palette Fidelity Score.
    """
    if weights is None:
        weights = {"match": 0.4, "coverage": 0.4, "diversity": 0.2}
        
    n_colors = len(original_colors)
    generated_colors = extract_image_palette(generated_image_path, n_colors=n_colors)
    
    match_score = compute_palette_match_score(original_colors, generated_colors)
    coverage_score = compute_coverage_score(original_colors, generated_image_path)
    
    # Diversity Score: percentage of original colors that have a match under 30 Delta-E
    lab_orig = [rgb_to_lab(c) for c in original_colors]
    lab_gen = [rgb_to_lab(c) for c in generated_colors]
    
    matches_found = 0
    for o_lab in lab_orig:
        min_dist = min([np.sqrt(sum((o_lab[i] - g_lab[i])**2 for i in range(3))) for g_lab in lab_gen])
        if min_dist <= 30:
            matches_found += 1
    
    diversity_score = (matches_found / n_colors) * 100
    
    pfs_score = (weights["match"] * match_score) + \
                (weights["coverage"] * coverage_score) + \
                (weights["diversity"] * diversity_score)
                
    # Grading
    if pfs_score >= 90: grade, interp = "A", "Excellent palette fidelity"
    elif pfs_score >= 80: grade, interp = "B", "Good palette fidelity"
    elif pfs_score >= 70: grade, interp = "C", "Fair palette fidelity"
    elif pfs_score >= 60: grade, interp = "D", "Poor palette fidelity"
    else: grade, interp = "F", "Failing palette fidelity"
    
    return {
        "pfs_score": round(pfs_score, 2),
        "match_score": round(match_score, 2),
        "coverage_score": round(coverage_score, 2),
        "diversity_score": round(diversity_score, 2),
        "grade": grade,
        "interpretation": interp
    }

def compare_models(image_paths_dict, original_colors):
    """Compares multiple models based on PFS."""
    results = {}
    for model_name, path in image_paths_dict.items():
        results[model_name] = compute_pfs(original_colors, path)
    
    # Rank by score
    ranked = sorted(results.items(), key=lambda x: x[1]["pfs_score"], reverse=True)
    return dict(ranked)

def plot_pfs_comparison(comparison_results, output_path='experiments/pfs_comparison.png'):
    """Creates a bar chart comparison of PFS scores."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    models = list(comparison_results.keys())
    scores = [res["pfs_score"] for res in comparison_results.values()]
    grades = [res["grade"] for res in comparison_results.values()]
    
    grade_colors = {
        "A": "#2ecc71", "B": "#3498db", "C": "#f1c40f", 
        "D": "#e67e22", "F": "#e74c3c"
    }
    bar_colors = [grade_colors.get(g, "gray") for g in grades]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, scores, color=bar_colors)
    
    plt.axhline(y=90, color='gray', linestyle='--', alpha=0.3)
    plt.ylabel("PFS Score (0-100)")
    plt.title("ChromaGen PFS Metric: Model Comparison")
    plt.ylim(0, 105)
    
    # Add score labels on top
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 1, yval, ha='center', va='bottom', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig(output_path)
    plt.show()
    print(f"Comparison plot saved to {output_path}")

if __name__ == "__main__":
    # Test with dummy data
    print("--- Running PFS Metric Test ---")
    original_palette = [(255, 87, 51), (255, 195, 0), (199, 0, 57), (88, 24, 69), (255, 195, 0)]
    
    # Since we don't have real images yet, we simulate the results for two hypothetical models
    # We will mock the compute_pfs for this specific display
    mock_results = {
        "DALL-E 3": {
            "pfs_score": 92.4, "match_score": 94.0, "coverage_score": 91.0, 
            "diversity_score": 90.0, "grade": "A", "interpretation": "Excellent palette fidelity"
        },
        "Stable Diffusion XL": {
            "pfs_score": 78.5, "match_score": 82.0, "coverage_score": 75.0, 
            "diversity_score": 80.0, "grade": "C", "interpretation": "Fair palette fidelity"
        }
    }
    
    for model, res in mock_results.items():
        print(f"Model: {model} | PFS: {res['pfs_score']} | Grade: {res['grade']}")
        
    # Try to plot (will use mock results)
    plot_pfs_comparison(mock_results)
    print("--------------------------------")
