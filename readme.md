# Project 2: Content-Based Image Retrieval

## Author
**Angela Tao, Xinwei Song**  
Northeastern University  
CS 5330 - Computer Vision

## Operating System & Development Environment
- **OS**: macOS (MacBook Pro)
- **Compiler**: g++ with C++11 support
- **IDE/Editor**: Terminal + text editor
- **OpenCV Version**: OpenCV 4.x
- **Build Tools**: pkg-config

## Project Overview
This project implements a content-based image retrieval (CBIR) system that finds similar images using multiple feature extraction methods and distance metrics. The system supports seven different matching approaches ranging from simple baseline features to deep neural network embeddings.

**Database**: Olympus image collection (1106 images)

## File Structure
```
.
├── csv_util.cpp                      # CSV utility functions
├── csv_util.h                        # CSV utility header
├── feature_extractor_v2.cpp          # Tasks 1-2: Extract baseline/histogram features
├── histogram_features.cpp            # Tasks 1-2: Baseline and histogram matching
├── feature_extractor_multi.cpp       # Task 3: Multi-histogram feature extraction
├── multi_histogram.cpp               # Task 3: Multi-histogram matching
├── feature_extractor_texture.cpp     # Task 4: Texture-color feature extraction
├── texture_color.cpp                 # Task 4: Texture-color matching
├── deep_network_matcher.cpp          # Task 5: DNN embedding matching
├── compare_methods.cpp               # Task 6: Method comparison tool
├── custom_matcher.cpp                # Task 7: Custom multi-feature fusion
├── interactive_search.cpp            # Extension: Interactive search tool
├── olympus/                          # Image database directory
├── ResNet18_olym.csv                 # Pre-computed DNN features
└── README.md                         # This file
```

## Compilation Instructions

### Compile All Programs

```bash
# Step 1: Compile CSV utilities (required for all programs)
g++ -c csv_util.cpp -o csv_util.o `pkg-config --cflags opencv4`

# Step 2: Compile all executables
g++ -o feature_extractor_v2 feature_extractor_v2.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o histogram_matcher histogram_features.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o feature_extractor_multi feature_extractor_multi.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o multi_histogram multi_histogram.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o feature_extractor_texture feature_extractor_texture.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o texture_color texture_color.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o deep_network_matcher deep_network_matcher.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o compare_methods compare_methods.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o custom_matcher custom_matcher.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o interactive_search interactive_search.cpp csv_util.o `pkg-config --cflags --libs opencv4`
```

## Running Instructions

### Task 1: Baseline Matching

**Extract Features:**
```bash
./feature_extractor_v2 olympus features_baseline.csv baseline
```

**Run Query:**
```bash
./histogram_matcher olympus/pic.1016.jpg features_baseline.csv 4 baseline
```

**Implementation:**
- Feature: 7×7 center pixels (147 values: 7×7×3 BGR channels)
- Distance: Sum of Squared Differences (SSD)
- Custom implementation (no OpenCV histogram functions)

**Results for pic.1016.jpg:**
```
Expected top 4 matches: pic.0986.jpg, pic.0641.jpg, pic.0547.jpg, pic.1013.jpg
All matches contain red objects, demonstrating baseline captures center color similarity
```

---

### Task 2: Histogram Matching

#### 2a. RG Chromaticity Histogram

**Extract Features:**
```bash
./feature_extractor_v2 olympus features_rg.csv rg_histogram
```

**Run Query:**
```bash
./histogram_matcher olympus/pic.0164.jpg features_rg.csv 4 rg_histogram
```

**Implementation:**
- Feature: 2D RG chromaticity histogram (16×16 = 256 bins)
- Chromaticity: r = R/(R+G+B), g = G/(R+G+B)
- Distance: Histogram intersection
- Custom implementation

**Results for pic.0164.jpg:**
```
Expected top 4 matches: pic.0080.jpg, pic.1032.jpg, pic.0461.jpg
All matches share similar blue sky color distribution
```

#### 2b. RGB Histogram

**Extract Features:**
```bash
./feature_extractor_v2 olympus features_rgb.csv rgb_histogram
```

**Run Query:**
```bash
./histogram_matcher olympus/pic.0164.jpg features_rgb.csv 4 rgb_histogram
```

**Implementation:**
- Feature: 3D RGB histogram (8×8×8 = 512 bins)
- Distance: Histogram intersection
- Custom implementation

**Results for pic.0164.jpg:**
```
Expected top 4 matches: pic.0110.jpg, pic.1032.jpg, pic.0092.jpg
RGB provides more discriminative matching than RG chromaticity alone
```

---

### Task 3: Multi-Histogram Matching

**Extract Features:**
```bash
./feature_extractor_multi olympus features_multi.csv
```

**Run Query:**
```bash
./multi_histogram olympus/pic.0274.jpg features_multi.csv 4
```

**Implementation:**
- Feature: Two RGB histograms representing top and bottom halves (8 bins each)
- Total size: 1024 values (512 × 2 regions)
- Distance: Weighted histogram intersection (weights: top=0.5, bottom=0.5)
- Custom implementation

**Results for pic.0274.jpg:**
```
Expected top 4 matches: pic.0273.jpg, pic.1032.jpg, pic.0409.jpg
Matches share similar spatial color distribution (blue sky on top, green/building on bottom)
```

---

### Task 4: Texture and Color

**Extract Features:**
```bash
./feature_extractor_texture olympus features_texture.csv
```

**Run Query:**
```bash
./texture_color olympus/pic.0535.jpg features_texture.csv 4
```

**Implementation:**
- Color: RGB histogram (8 bins per channel = 512 values)
- Texture: Sobel magnitude histogram (16 bins)
- Total size: 528 values
- Distance: Weighted histogram intersection (color=0.5, texture=0.5)
- Sobel using OpenCV (allowed per assignment)

**Actual Results for pic.0535.jpg:**
```
Using texture-color matching (Sobel magnitude + RGB histogram)
Color bins: 8^3 = 512
Texture bins: 16
Target feature vector size: 528
Weights: color=0.5, texture=0.5
Loaded 1106 images from database

Top 4 matches for olympus/pic.0535.jpg:
================================================
1. pic.0535.jpg (intersection: 0.999013)
2. pic.0853.jpg (intersection: 0.832003)
3. pic.0605.jpg (intersection: 0.824226)
4. pic.0708.jpg (intersection: 0.823599)

Analysis: Matches share similar texture patterns and color distribution,
showing the combination improves matching quality vs. color or texture alone.
```

---

### Task 5: Deep Network Embeddings

**No Feature Extraction Required** (features pre-computed in ResNet18_olym.csv)

**Run Queries:**
```bash
# Test with SSD distance
./deep_network_matcher pic.0893.jpg ResNet18_olym.csv 4 ssd
./deep_network_matcher pic.0164.jpg ResNet18_olym.csv 4 ssd

# Test with Cosine distance
./deep_network_matcher pic.0893.jpg ResNet18_olym.csv 4 cosine
./deep_network_matcher pic.0164.jpg ResNet18_olym.csv 4 cosine
```

**Implementation:**
- Feature: ResNet18 global average pooling output (512 dimensions)
- Distance metrics: SSD and Cosine distance
- Cosine distance: d(v1,v2) = 1 - cos(θ) where θ is angle between vectors
- Features read from CSV file (not computed dynamically)

**Actual Results:**

**pic.0893.jpg with SSD:**
```
Top 4 matches:
1. pic.0893.jpg (distance: 0)
2. pic.0897.jpg (distance: 168.773)
3. pic.0136.jpg (distance: 208.362)
4. pic.0885.jpg (distance: 250.273)
```

**pic.0893.jpg with Cosine Distance:**
```
Top 4 matches:
1. pic.0893.jpg (distance: -2.22045e-16) [~0, floating point precision]
2. pic.0897.jpg (distance: 0.151768)
3. pic.0136.jpg (distance: 0.176157)
4. pic.0146.jpg (distance: 0.224857)
```

**pic.0164.jpg with SSD:**
```
Top 4 matches:
1. pic.0164.jpg (distance: 0)
2. pic.0213.jpg (distance: 149.049)
3. pic.1032.jpg (distance: 172.578)
4. pic.0543.jpg (distance: 179.482)
```

**pic.0164.jpg with Cosine Distance:**
```
Top 4 matches:
1. pic.0164.jpg (distance: 0)
2. pic.1032.jpg (distance: 0.212189)
3. pic.0213.jpg (distance: 0.212836)
4. pic.0690.jpg (distance: 0.235137)
```

**Observations:**
- Cosine vs SSD produce different ranking orders for some matches
- Cosine distance works well for high-dimensional deep embeddings
- Both metrics correctly produce distance ≈ 0 for self-matches

---

### Task 6: Compare DNN Embeddings and Classic Features

**Run Comparison:**
```bash
./compare_methods pic.1072.jpg
./compare_methods pic.0948.jpg
./compare_methods pic.0734.jpg
```

**Implementation:**
- Compares three methods: RGB Histogram, Texture+Color, DNN Embedding
- Shows top 3 matches for each method
- Highlights differences in matching strategies

**Actual Results:**

**Comparison 1: pic.1072.jpg**
```
RGB Histogram (8 bins):
1. pic.1072.jpg (0.999)
2. pic.0937.jpg (0.706)
3. pic.0732.jpg (0.685)

Texture + Color (Sobel + RGB):
1. pic.1072.jpg (0.999)
2. pic.0701.jpg (0.821)
3. pic.0234.jpg (0.804)

DNN Embedding (ResNet18, Cosine):
1. pic.1072.jpg (0.000)
2. pic.0143.jpg (0.161)
3. pic.0863.jpg (0.200)
```

**Comparison 2: pic.0948.jpg**
```
RGB Histogram (8 bins):
1. pic.0948.jpg (1.000)
2. pic.0217.jpg (0.750)
3. pic.0675.jpg (0.734)

Texture + Color (Sobel + RGB):
1. pic.0948.jpg (1.000)
2. pic.0891.jpg (0.829)
3. pic.0661.jpg (0.816)

DNN Embedding (ResNet18, Cosine):
1. pic.0948.jpg (0.000)
2. pic.0930.jpg (0.128)
3. pic.0960.jpg (0.200)
```

**Comparison 3: pic.0734.jpg**
```
RGB Histogram (8 bins):
1. pic.0734.jpg (1.000)
2. pic.0450.jpg (0.738)
3. pic.0577.jpg (0.723)

Texture + Color (Sobel + RGB):
1. pic.0734.jpg (1.000)
2. pic.0255.jpg (0.821)
3. pic.0191.jpg (0.818)

DNN Embedding (ResNet18, Cosine):
1. pic.0734.jpg (0.000)
2. pic.0731.jpg (0.155)
3. pic.0735.jpg (0.165)
```

**Analysis:**

**Key Observations:**
1. **DNN shows much lower distances** (0.12-0.20) vs classic features (0.70-0.83), indicating stronger similarity scores
2. **pic.0734.jpg with DNN** found pic.0731.jpg and pic.0735.jpg - sequential numbers suggest same scene/sequence. DNN captured semantic similarity that classic features missed
3. **Each method finds different matches**, showing they capture different aspects:
   - RGB Histogram: pure color similarity
   - Texture + Color: patterns + color combined
   - DNN: high-level semantic concepts

**Is DNN Always Better?**
No - it depends on the use case:
- **DNN better for**: Semantic similarity, object recognition, scene understanding
- **Classic features better for**: Specific color matching, simple/fast queries, interpretable results, when training data differs from query domain
- **Combined approach best for**: Balanced semantic and visual similarity

---

### Task 7: Custom Design - Multi-Feature Fusion

**Run Custom Matcher:**
```bash
./custom_matcher pic.1072.jpg 5
./custom_matcher pic.0948.jpg 5
```

**Implementation:**
- **Feature Combination**: DNN (ResNet18) + RGB Color Histogram + Texture (Sobel)
- **Weights**: DNN=0.5, Color=0.25, Texture=0.25
- **Rationale**: Emphasize semantic understanding (DNN) while preserving fine-grained color/texture details
- **Distance**: Weighted combination of normalized distances
- **Output**: Shows both most similar AND least similar images with component breakdown

**Actual Results:**

**Test 1: pic.1072.jpg**
```
========================================
CUSTOM MATCHER: Multi-Feature Fusion
========================================
Target: pic.1072.jpg
Weights: DNN=0.5, Color=0.25, Texture=0.25

Top 5 MOST SIMILAR matches:
================================================
1. pic.1072.jpg
   Combined: 0.00015 (DNN: 0.000, Color: 0.0006, Texture: -0.00000)
2. pic.0143.jpg
   Combined: 0.2418 (DNN: 0.161, Color: 0.453, Texture: 0.192)
3. pic.0331.jpg
   Combined: 0.2533 (DNN: 0.230, Color: 0.499, Texture: 0.054)
4. pic.0328.jpg
   Combined: 0.2680 (DNN: 0.247, Color: 0.487, Texture: 0.090)
5. pic.0431.jpg
   Combined: 0.2712 (DNN: 0.252, Color: 0.522, Texture: 0.059)

Top 5 LEAST SIMILAR matches:
================================================
1. pic.0557.jpg
   Combined: 0.6993 (DNN: 0.572, Color: 0.908, Texture: 0.745)
2. pic.0850.jpg
   Combined: 0.6981 (DNN: 0.594, Color: 0.852, Texture: 0.753)
3. pic.0549.jpg
   Combined: 0.6959 (DNN: 0.555, Color: 0.872, Texture: 0.801)
4. pic.0962.jpg
   Combined: 0.6808 (DNN: 0.549, Color: 0.817, Texture: 0.808)
5. pic.0052.jpg
   Combined: 0.6785 (DNN: 0.592, Color: 0.771, Texture: 0.759)
```

**Test 2: pic.0948.jpg**
```
========================================
CUSTOM MATCHER: Multi-Feature Fusion
========================================
Target: pic.0948.jpg
Weights: DNN=0.5, Color=0.25, Texture=0.25

Top 5 MOST SIMILAR matches:
================================================
1. pic.0948.jpg
   Combined: 0.00005 (DNN: 0.000, Color: 0.0004, Texture: -0.0002)
2. pic.0047.jpg
   Combined: 0.2878 (DNN: 0.416, Color: 0.307, Texture: 0.012)
3. pic.0972.jpg
   Combined: 0.3118 (DNN: 0.217, Color: 0.798, Texture: 0.015)
4. pic.0451.jpg
   Combined: 0.3191 (DNN: 0.344, Color: 0.514, Texture: 0.074)
5. pic.0064.jpg
   Combined: 0.3217 (DNN: 0.360, Color: 0.540, Texture: 0.026)

Top 5 LEAST SIMILAR matches:
================================================
1. pic.0557.jpg
   Combined: 0.6858 (DNN: 0.562, Color: 0.934, Texture: 0.685)
2. pic.0081.jpg
   Combined: 0.6400 (DNN: 0.469, Color: 0.880, Texture: 0.743)
3. pic.0052.jpg
   Combined: 0.6330 (DNN: 0.461, Color: 0.909, Texture: 0.701)
4. pic.0726.jpg
   Combined: 0.6277 (DNN: 0.473, Color: 0.917, Texture: 0.648)
5. pic.0587.jpg
   Combined: 0.6221 (DNN: 0.438, Color: 0.887, Texture: 0.726)
```

**Design Evaluation:**

**Advantages:**
- **Balanced matching**: Combines semantic (DNN), color, and texture cues
- **Interpretable**: Component breakdown shows which feature drives each match
- **Robust**: Not over-reliant on any single feature type
- **Validation**: Least similar results show consistently high distances across all features

**When It Works Best:**
- Images where both semantic AND visual details matter
- Queries requiring balanced similarity across multiple dimensions
- Applications needing interpretable results

**Limitations:**
- Requires multiple pre-computed feature databases
- Fixed weights may not be optimal for all query types
- Higher computational cost than single-feature methods

---

## Extensions

### Extension 1: Interactive Search Tool

**Run Interactive Tool:**
```bash
./interactive_search
```

**Usage:**
```
Enter image name (or 'quit' to exit): pic.0587.jpg
Number of results (default 5): 4
```

**Features:**
- Interactive command-line interface
- Quick testing of multiple queries without recompiling
- Customizable number of results
- Fast searches using pre-loaded DNN features
- User-friendly for rapid experimentation

**Example Session:**
```
========================================
Interactive Image Search Tool
========================================
Loading ResNet18 features...
Loaded 1106 images

========================================
Enter image name (or 'quit' to exit): pic.0587.jpg
Number of results (default 5): 4

Top 4 matches for pic.0587.jpg:
-----------------------------------
1. pic.0587.jpg (0.0)
2. pic.1101.jpg (0.184)
3. pic.0611.jpg (0.196)
4. pic.0543.jpg (0.211)

========================================
Enter image name (or 'quit' to exit): quit
Goodbye!
```

**Benefits:**
- No need to recompile for different queries
- Enables rapid experimentation and testing
- Useful for demonstrating the system to non-technical users
- Supports exploratory data analysis

---

## Method Summary Comparison

| Task | Method | Feature Size | Distance Metric | Custom Code |
|------|--------|--------------|-----------------|-------------|
| 1 | Baseline | 147 | SSD | ✓ SSD |
| 2a | RG Chromaticity | 256 | Intersection | ✓ Histogram + Intersection |
| 2b | RGB Histogram | 512 | Intersection | ✓ Histogram + Intersection |
| 3 | Multi-Histogram | 1024 | Intersection | ✓ Spatial + Intersection |
| 4 | Texture + Color | 528 | Intersection | ✓ Sobel histogram + Intersection |
| 5 | DNN Embedding | 512 | SSD / Cosine | ✓ Cosine distance |
| 6 | Comparison Tool | - | Multiple | Tool for analysis |
| 7 | Custom Fusion | 1024 | Weighted | ✓ Multi-feature fusion |

## Complete Workflow Example

```bash
# 1. Compile everything
g++ -c csv_util.cpp -o csv_util.o `pkg-config --cflags opencv4`
g++ -o feature_extractor_v2 feature_extractor_v2.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o histogram_matcher histogram_features.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o feature_extractor_multi feature_extractor_multi.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o multi_histogram multi_histogram.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o feature_extractor_texture feature_extractor_texture.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o texture_color texture_color.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o deep_network_matcher deep_network_matcher.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o compare_methods compare_methods.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o custom_matcher custom_matcher.cpp csv_util.o `pkg-config --cflags --libs opencv4`
g++ -o interactive_search interactive_search.cpp csv_util.o `pkg-config --cflags --libs opencv4`

# 2. Extract features (Tasks 1-4)
./feature_extractor_v2 olympus features_baseline.csv baseline
./feature_extractor_v2 olympus features_rg.csv rg_histogram
./feature_extractor_v2 olympus features_rgb.csv rgb_histogram
./feature_extractor_multi olympus features_multi.csv
./feature_extractor_texture olympus features_texture.csv

# 3. Run all required task queries
./histogram_matcher olympus/pic.1016.jpg features_baseline.csv 4 baseline
./histogram_matcher olympus/pic.0164.jpg features_rg.csv 4 rg_histogram
./histogram_matcher olympus/pic.0164.jpg features_rgb.csv 4 rgb_histogram
./multi_histogram olympus/pic.0274.jpg features_multi.csv 4
./texture_color olympus/pic.0535.jpg features_texture.csv 4
./deep_network_matcher pic.0893.jpg ResNet18_olym.csv 4 ssd
./deep_network_matcher pic.0893.jpg ResNet18_olym.csv 4 cosine
./deep_network_matcher pic.0164.jpg ResNet18_olym.csv 4 ssd
./deep_network_matcher pic.0164.jpg ResNet18_olym.csv 4 cosine
./compare_methods pic.1072.jpg
./compare_methods pic.0948.jpg
./compare_methods pic.0734.jpg
./custom_matcher pic.1072.jpg 5
./custom_matcher pic.0948.jpg 5

# 4. Try the interactive extension
./interactive_search
```

## Troubleshooting

**Compilation Issues:**
```bash
# Check OpenCV installation
pkg-config --modversion opencv4

# If opencv4 not found, try opencv
pkg-config --modversion opencv
```

**Runtime Issues:**
- **"Unable to open feature file"**: Extract features first using appropriate feature extractor
- **"Feature vectors have different sizes"**: Ensure extraction method matches query method
- **"Cannot open directory"**: Verify directory path (use `olympus` not `olympus/`)
- **"Image not found"**: Check exact filename including extension (e.g., `pic.0893.jpg`)

## Assignment Requirements Checklist

✅ **Task 1**: Baseline 7×7 center matching with custom SSD  
✅ **Task 2**: Color histograms (RG chromaticity + RGB) with custom intersection  
✅ **Task 3**: Multi-histogram with spatial regions and weighted combination  
✅ **Task 4**: Texture (Sobel magnitude) + Color with equal weighting  
✅ **Task 5**: DNN embeddings with SSD and cosine distance metrics  
✅ **Task 6**: Comparison of DNN vs classic features on 3 test images  
✅ **Task 7**: Custom multi-feature fusion design with evaluation  
✅ **Extension**: Interactive search tool for rapid experimentation  
✅ Two-program architecture (feature extraction + matching)  
✅ CSV-based feature storage and retrieval  
✅ Command-line interface with no hardcoded paths  
✅ Custom implementations (histograms, SSD, intersection, cosine)  

## Video Links
*(No videos submitted for this project)*

## References
- Bruce A. Maxwell, CS 5330 Computer Vision Course Materials
- CSV utility code provided by course
- ResNet18 features pre-computed and provided
- OpenCV Documentation: https://docs.opencv.org/

## License
Educational use only - CS 5330 Computer Vision Course Project, Spring 2026