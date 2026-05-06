import colorsys

def get_color_name(rgb):
    """Helper to convert RGB to a basic human-readable color name."""
    r, g, b = [x/255.0 for x in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    
    if s < 0.1:
        if v < 0.2: return "black"
        if v > 0.8: return "white"
        return "gray"
        
    # Hue ranges (0-1)
    if h < 0.027 or h > 0.972: return "red"
    if h < 0.125: return "orange"
    if h < 0.194: return "yellow"
    if h < 0.444: return "green"
    if h < 0.694: return "blue"
    if h < 0.805: return "purple"
    if h < 0.972: return "pink"
    return "red"

def build_color_prompt_segment(roles, hex_codes):
    """
    Builds a detailed color description string.
    """
    segments = []
    
    if "dominant" in roles:
        rgb = roles["dominant"]
        name = get_color_name(rgb)
        hex_code = '#{:02x}{:02x}{:02x}'.format(*rgb)
        segments.append(f"dominant color {hex_code} ({name})")
        
    if "highlight" in roles:
        rgb = roles["highlight"]
        name = get_color_name(rgb)
        hex_code = '#{:02x}{:02x}{:02x}'.format(*rgb)
        segments.append(f"highlights in {hex_code} (bright {name})")
        
    if "shadow" in roles:
        rgb = roles["shadow"]
        name = get_color_name(rgb)
        hex_code = '#{:02x}{:02x}{:02x}'.format(*rgb)
        segments.append(f"deep shadows in {hex_code} (dark {name})")
        
    return ", ".join(segments)

def build_mood_prompt_segment(mood, psychology):
    """
    Builds atmospheric/stylistic prompt addition.
    """
    temp = mood.get("temperature", "neutral")
    energy = mood.get("energy", "balanced")
    overall = mood.get("overall_mood", "balanced")
    
    return f"evoking {temp} and {energy} vibes, with a {overall} atmosphere"

def build_style_prompt_segment(mood):
    """
    Suggests artistic style additions based on mood.
    """
    temp = mood.get("temperature", "neutral")
    energy = mood.get("energy", "balanced")
    lum = mood.get("luminosity", "balanced")
    overall = mood.get("overall_mood", "balanced")
    
    if temp == "warm" and energy == "energetic":
        return "vibrant, dynamic lighting, rich saturated colors"
    if temp == "cool" and energy == "calm":
        return "soft diffused lighting, peaceful muted tones"
    if lum == "dark" and overall == "mysterious":
        return "dramatic shadows, high contrast, moody atmosphere"
    if lum == "bright" and overall == "cheerful":
        return "soft warm lighting, airy and light atmosphere"
        
    # Default fallbacks
    if lum == "dark":
        return "low-key lighting, deep shadows, cinematic"
    if lum == "bright":
        return "high-key lighting, bright highlights, clean"
        
    return "professional studio lighting, high detail, balanced composition"

def build_generation_prompt(object_name, analysis):
    """
    MASTER FUNCTION - Combines all segments into a powerful prompt dict.
    """
    roles = analysis.get("roles", {})
    hex_codes = analysis.get("hex_codes", [])
    mood = analysis.get("mood", {})
    psychology = analysis.get("psychology", "")
    palette_name = analysis.get("palette_name", "Custom Palette")
    
    color_segment = build_color_prompt_segment(roles, hex_codes)
    mood_segment = build_mood_prompt_segment(mood, psychology)
    style_segment = build_style_prompt_segment(mood)
    
    positive = f"A beautiful {object_name}, {color_segment}, {mood_segment}, {style_segment}, highly detailed, professional photography, 8k resolution, studio lighting"
    negative = "wrong colors, different palette, low quality, blurry, watermark, out of palette colors, distorted, grainy"
    
    return {
        "positive": positive,
        "negative": negative,
        "object": object_name,
        "palette_name": palette_name,
        "mood_summary": f"{mood.get('temperature')} {mood.get('energy')} {mood.get('overall_mood')}"
    }

def build_sd_prompt(object_name, analysis):
    """
    Builds Stable Diffusion optimized version with weightings.
    """
    roles = analysis.get("roles", {})
    mood = analysis.get("mood", {})
    
    dom_rgb = roles.get("dominant", (0, 0, 0))
    dom_name = get_color_name(dom_rgb)
    dom_hex = '#{:02x}{:02x}{:02x}'.format(*dom_rgb)
    
    temp = mood.get("temperature", "neutral")
    
    prompt = f"({dom_name} {object_name}:1.4), ({dom_hex} color:1.3), ({temp} palette:1.2), high quality, 8k, photorealistic"
    return prompt

def build_dalle_prompt(object_name, analysis):
    """
    Builds DALL-E 3 optimized version with natural language.
    """
    gen_data = build_generation_prompt(object_name, analysis)
    # DALL-E 3 loves the more descriptive positive prompt we built
    return f"Create an image of {gen_data['positive']}. The color scheme should strictly follow the {gen_data['palette_name']} style."

if __name__ == "__main__":
    # Import analysis purely for the test case
    try:
        from palette_analysis import analyze_palette
    except ImportError:
        # Fallback if names/paths are tricky in some environments
        import sys
        import os
        sys.path.append(os.getcwd())
        from modules.palette_analysis import analyze_palette

    # Test colors as requested
    colors = [(255, 87, 51), (255, 195, 0), (199, 0, 57), (88, 24, 69), (255, 195, 0)]
    percentages = [0.35, 0.25, 0.20, 0.12, 0.08] # Using 0-1 as per my analysis script
    
    analysis = analyze_palette(colors, percentages)
    
    print("--- Prompt Builder Test (Object: 'vase') ---")
    sd_prompt = build_sd_prompt("vase", analysis)
    dalle_prompt = build_dalle_prompt("vase", analysis)
    master_prompt = build_generation_prompt("vase", analysis)

    print(f"\n[STABLE DIFFUSION PROMPT]\n{sd_prompt}")
    print(f"\n[DALL-E 3 PROMPT]\n{dalle_prompt}")
    print(f"\n[NEGATIVE PROMPT]\n{master_prompt['negative']}")
    print("\n-------------------------------------------")
