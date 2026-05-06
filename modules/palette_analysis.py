import numpy as np
import colorsys

def rgb_to_hls(rgb):
    """Helper to convert 0-255 RGB to 0-1 HLS."""
    return colorsys.rgb_to_hls(rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0)

def rgb_to_hsv(rgb):
    """Helper to convert 0-255 RGB to 0-1 HSV."""
    return colorsys.rgb_to_hsv(rgb[0]/255.0, rgb[1]/255.0, rgb[2]/255.0)

def assign_color_roles(colors, percentages):
    """
    Assigns each color a role based on luminance, percentage, and saturation.
    
    Roles:
        highlight: lightest color (highest luminance)
        shadow: darkest color (lowest luminance)
        dominant: highest percentage color
        accent: most saturated color
        midtone: a color between highlight and shadow
    """
    if not colors:
        return {}

    # Convert to HLS/HSV for analysis
    hls_colors = [rgb_to_hls(c) for c in colors]
    hsv_colors = [rgb_to_hsv(c) for c in colors]
    
    # Indices for various metrics
    luminances = [h[1] for h in hls_colors]
    saturations = [h[1] for h in hsv_colors]
    
    idx_highlight = int(np.argmax(luminances))
    idx_shadow = int(np.argmin(luminances))
    idx_dominant = int(np.argmax(percentages))
    idx_accent = int(np.argmax(saturations))
    
    # For midtone, find a color that isn't the highlight or shadow and has 'middle' luminance
    # If only 2 colors, midtone will overlap. If > 2, we pick one from the middle.
    sorted_lum_indices = np.argsort(luminances)
    if len(colors) > 2:
        idx_midtone = int(sorted_lum_indices[len(colors) // 2])
    else:
        idx_midtone = int(sorted_lum_indices[0]) # Fallback

    roles = {
        "highlight": tuple(colors[idx_highlight]),
        "shadow": tuple(colors[idx_shadow]),
        "dominant": tuple(colors[idx_dominant]),
        "accent": tuple(colors[idx_accent]),
        "midtone": tuple(colors[idx_midtone])
    }
    
    return roles

def detect_mood(colors):
    """
    Analyzes the palette using color psychology rules.
    """
    if not colors:
        return {}
        
    hsv_colors = [rgb_to_hsv(c) for c in colors]
    hues = [h[0] for h in hsv_colors]
    saturations = [h[1] for h in hsv_colors]
    values = [h[2] for h in hsv_colors]
    
    # Warmth score: Hue 0-60 (Red to Yellow) and 300-360 (Magenta to Red) are warm
    # Cool score: Hue 120-240 (Green to Blue) are cool
    warm_count = 0
    cool_count = 0
    for h in hues:
        if h <= 0.17 or h >= 0.83: # approx 0-60 and 300-360
            warm_count += 1
        elif 0.33 <= h <= 0.75: # approx 120-270
            cool_count += 1
            
    if warm_count > cool_count:
        temp = "warm"
    elif cool_count > warm_count:
        temp = "cool"
    else:
        temp = "neutral"
        
    avg_sat = np.mean(saturations)
    if avg_sat > 0.6:
        energy = "energetic"
    elif avg_sat < 0.25:
        energy = "calm"
    else:
        energy = "balanced"
        
    avg_val = np.mean(values)
    if avg_val > 0.7:
        lum = "bright"
    elif avg_val < 0.3:
        lum = "dark"
    else:
        lum = "balanced"
        
    # Overall Mood logic
    if temp == "warm" and energy == "energetic":
        overall = "energetic"
    elif temp == "warm" and lum == "bright":
        overall = "cheerful"
    elif temp == "cool" and energy == "calm":
        overall = "serene"
    elif temp == "cool" and lum == "dark":
        overall = "mysterious"
    elif lum == "dark" and energy == "energetic":
        overall = "dramatic"
    elif energy == "calm" and lum == "dark":
        overall = "melancholic"
    else:
        overall = "balanced"
        
    return {
        "temperature": temp,
        "energy": energy,
        "luminosity": lum,
        "overall_mood": overall
    }

def get_color_psychology(mood_dict):
    """Returns a text description based on the mood dictionary."""
    temp = mood_dict.get("temperature", "neutral")
    energy = mood_dict.get("energy", "balanced")
    overall = mood_dict.get("overall_mood", "balanced")
    
    descriptions = {
        "energetic": "This palette evokes high energy and boldness, perfect for making a strong statement.",
        "cheerful": "This palette radiates positivity and warmth, creating a friendly and inviting atmosphere.",
        "serene": "This palette communicates tranquility and peace, suggesting stability and calm.",
        "mysterious": "This palette carries a sense of depth and mystery, evoking sophistication or intrigue.",
        "dramatic": "This palette is intense and high-contrast, suggesting power and strong emotion.",
        "melancholic": "This palette is subdued and quiet, evoking a sense of introspection or nostalgia.",
        "balanced": "This palette is well-balanced and versatile, suitable for a wide range of applications."
    }
    
    base_text = descriptions.get(overall, descriptions["balanced"])
    
    # Add more detail based on temperature
    if temp == "warm":
        base_text += " It suggests passion, creativity, and visceral comfort."
    elif temp == "cool":
        base_text += " It suggests professionalism, tech-focus, or natural freshness."
        
    return base_text

def generate_palette_name(mood, roles):
    """Generates a creative name for the palette."""
    dominant_rgb = roles.get("dominant", (128, 128, 128))
    h, l, s = rgb_to_hls(dominant_rgb)
    
    # Determine color name for the dominant color
    if s < 0.1:
        color_name = "Monochrome"
    elif h < 0.05 or h > 0.95:
        color_name = "Crimson" if l < 0.5 else "Rose"
    elif h < 0.15:
        color_name = "Amber" if l < 0.5 else "Gold"
    elif h < 0.25:
        color_name = "Earth" if l < 0.4 else "Sun"
    elif h < 0.45:
        color_name = "Forest" if l < 0.4 else "Meadow"
    elif h < 0.55:
        color_name = "Cyan"
    elif h < 0.75:
        color_name = "Ocean" if l < 0.4 else "Sky"
    elif h < 0.85:
        color_name = "Royal" if l < 0.4 else "Lavender"
    else:
        color_name = "Twilight"

    mood_name = mood.get("overall_mood", "Balanced").capitalize()
    
    # Specific mappings for requested examples
    if mood_name == "Cheerful" and color_name in ["Sun", "Gold", "Amber"]:
        return "Warm Sunset"
    if mood_name == "Serene" and color_name in ["Ocean", "Sky"]:
        return "Cool Ocean"
    if mood_name == "Mysterious" and color_name in ["Royal", "Twilight", "Crimson"]:
        return "Dramatic Midnight"
    if mood_name == "Serene" and color_name in ["Forest", "Meadow"]:
        return "Serene Forest"
    if mood_name == "Energetic" and color_name in ["Crimson", "Amber"]:
        return "Energetic Flame"
        
    return f"{mood_name} {color_name}"

def analyze_palette(colors, percentages):
    """Master function that calls all analysis functions."""
    roles = assign_color_roles(colors, percentages)
    mood = detect_mood(colors)
    psychology = get_color_psychology(mood)
    name = generate_palette_name(mood, roles)
    
    def rgb_to_hex(rgb):
        return '#{:02x}{:02x}{:02x}'.format(int(rgb[0]), int(rgb[1]), int(rgb[2]))
        
    return {
        "colors": colors,
        "percentages": percentages,
        "hex_codes": [rgb_to_hex(c) for c in colors],
        "roles": roles,
        "mood": mood,
        "psychology": psychology,
        "palette_name": name
    }

if __name__ == "__main__":
    # Test with sample colors
    # 1. A warm sunset-like palette
    sample_colors = [
        (255, 87, 51),   # Vivid Orange
        (255, 189, 51),  # Golden Yellow
        (199, 0, 57),    # Deep Red
        (88, 24, 69),    # Dark Purple
        (255, 195, 0)    # Bright Yellow
    ]
    sample_percentages = [0.4, 0.25, 0.15, 0.1, 0.1]
    
    print("--- Running Palette Analysis Test ---")
    analysis = analyze_palette(sample_colors, sample_percentages)
    
    print(f"Palette Name: {analysis['palette_name']}")
    print(f"Mood: {analysis['mood']}")
    print(f"Psychology: {analysis['psychology']}")
    print("\nRoles:")
    for role, color in analysis['roles'].items():
        print(f"  {role}: {color}")
    
    print("\nHex Codes:", analysis['hex_codes'])
    print("-------------------------------------")
