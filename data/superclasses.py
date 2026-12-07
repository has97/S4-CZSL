"""LLM-derived semantic superclass mappings for UT-Zappos and MIT-States.

These fixed semantic hierarchies serve as stable anchors for the two-level
superclass contrastive regularization described in Section 4.2 of the paper.
"""

from typing import Dict, List, Tuple

UT_ZAPPOS_ATTR_SUPERCATS: Dict[str, List[str]] = {
    "natural_fibers": ["cotton", "wool", "sheepskin"],
    "leather_and_hides": [
        "leather", "thick leather", "shiny leather",
        "suede", "nubuck", "hairy leather",
    ],
    "synthetic_and_manmade": [
        "fake fur", "fake leather", "synthetic",
        "nylon", "rubber", "canvas", "satin",
    ],
}

UT_ZAPPOS_OBJ_SUPERCATS: Dict[str, List[str]] = {
    "boots": ["ankle boots", "midcalf boots", "kneehigh boots"],
    "formal_and_dress_shoes": [
        "heels", "oxford shoes", "loafers", "flats shoes",
    ],
    "casual_and_daily_wear": [
        "sandals", "boatshoes", "clogs shoes",
    ],
    "sport_and_active": ["sneakers"],
    "indoor_and_comfort": ["slippers"],
}

MIT_STATES_ATTR_SUPERCATS: Dict[str, List[str]] = {
    "size_and_scale": [
        "heavy", "huge", "large", "lightweight", "narrow", "short",
        "small", "tall", "thick", "thin", "tiny", "wide",
    ],
    "physical_condition": [
        "broken", "chipped", "cracked", "crushed", "dented", "eroded",
        "frayed", "ripped", "rusty", "scratched", "shattered", "splintered",
        "torn", "weathered", "worn",
    ],
    "age_and_temporal": [
        "ancient", "fresh", "modern", "new", "old", "young",
    ],
    "surface_properties": [
        "brushed", "clean", "dirty", "dull", "grimy", "painted",
        "rough", "shiny", "smooth", "unpainted",
    ],
    "shape_and_form": [
        "bent", "coiled", "creased", "crinkled", "crumpled", "curved",
        "draped", "fallen", "folded", "ruffled", "standing", "straight",
        "toppled", "upright", "winding", "wrinkled",
    ],
    "processing_and_preparation": [
        "browned", "burnt", "caramelized", "cooked", "cored", "cut",
        "diced", "frozen", "mashed", "melted", "molten", "peeled",
        "pressed", "pureed", "raw", "sliced", "steaming", "thawed", "whipped",
    ],
    "environmental_and_weather": [
        "barren", "cloudy", "damp", "dry", "foggy", "mossy",
        "muddy", "sunny", "verdant", "wet", "wilted", "windblown",
    ],
    "fullness_and_completeness": [
        "closed", "cluttered", "deflated", "empty", "filled", "full",
        "inflated", "loose", "open", "spilled", "squished", "tight",
    ],
    "visual_appearance": [
        "blunt", "bright", "clear", "dark", "engraved", "moldy",
        "murky", "pierced", "ripe", "runny", "sharp", "unripe", "viscous",
    ],
}

MIT_STATES_OBJ_SUPERCATS: Dict[str, List[str]] = {
    "natural_elements": [
        "bay", "beach", "boulder", "branch", "bubble", "bush", "canyon",
        "cave", "cliff", "cloud", "coast", "creek", "desert", "dirt", "dust",
        "field", "fire", "flame", "forest", "ground", "ice", "island",
        "jungle", "lake", "leaf", "lightning", "log", "moss", "mountain",
        "mud", "nest", "ocean", "pond", "pool", "redwood", "river", "rock",
        "roots", "sand", "sea", "shore", "sky", "smoke", "snow", "stone",
        "stream", "tree", "valley", "water", "wave", "well",
    ],
    "animals_and_living": [
        "animal", "bear", "cat", "chicken", "dog", "elephant", "fish",
        "flower", "horse", "iguana", "palm", "plant", "salmon", "snake",
        "tiger", "tulip",
    ],
    "food_and_consumables": [
        "apple", "banana", "bean", "beef", "berry", "bread", "butter",
        "cake", "candy", "cheese", "chocolate", "coffee", "cookie", "eggs",
        "fig", "fruit", "garlic", "lemon", "meat", "milk", "nut", "oil",
        "orange", "pasta", "paste", "pear", "persimmon", "pie", "pizza",
        "potato", "salad", "sandwich", "sauce", "seafood", "soup", "sugar",
        "tea", "tomato", "vegetable",
    ],
    "materials_and_substances": [
        "aluminum", "brass", "bronze", "ceramic", "clay", "coal", "concrete",
        "copper", "cotton", "diamond", "fabric", "foam", "gemstone", "glass",
        "granite", "lead", "metal", "paint", "plastic", "rubber", "silk",
        "steel", "velvet", "wax", "wood", "wool",
    ],
    "built_environment": [
        "basement", "bathroom", "bridge", "building", "castle", "ceiling",
        "church", "city", "column", "deck", "door", "farm", "fence", "floor",
        "frame", "garage", "garden", "gate", "highway", "house", "kitchen",
        "library", "road", "roof", "room", "shower", "steps", "street",
        "tile", "tower", "town", "trail", "wall", "window",
    ],
    "clothing_and_accessories": [
        "armor", "belt", "bracelet", "clothes", "coat", "dress", "glasses",
        "hat", "jacket", "jewelry", "necklace", "pants", "ribbon", "ring",
        "shirt", "shoes", "shorts", "tie",
    ],
    "electronics_and_technology": [
        "camera", "clock", "computer", "keyboard", "laptop", "lightbulb", "phone",
    ],
    "furniture_and_household": [
        "bag", "basket", "bed", "bottle", "bowl", "box", "bucket", "cabinet",
        "carpet", "chair", "desk", "furniture", "mat", "mirror", "plate",
        "pot", "table", "vacuum",
    ],
    "tools_and_implements": [
        "ball", "balloon", "blade", "book", "cable", "candle", "card",
        "chains", "coin", "cord", "drum", "envelope", "fan", "gear",
        "handle", "hose", "key", "knife", "newspaper", "paper", "penny",
        "rope", "screw", "shell", "sword", "thread", "tire", "toy", "tube",
        "wheel", "wire",
    ],
    "transportation": ["bike", "boat", "bus", "car", "truck"],
}


def get_superclasses(dataset_name: str) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Return (attr_supercats, obj_supercats) for a supported dataset."""
    key = dataset_name.lower().replace("-", "").replace("_", "")
    if key in ("utzappos", "utzap50k", "zappos"):
        return UT_ZAPPOS_ATTR_SUPERCATS, UT_ZAPPOS_OBJ_SUPERCATS
    if key in ("mitstates", "mit"):
        return MIT_STATES_ATTR_SUPERCATS, MIT_STATES_OBJ_SUPERCATS
    raise ValueError(f"Unsupported dataset for superclasses: {dataset_name!r}")
