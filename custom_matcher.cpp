// custom_matcher.cpp
// Task 7: Custom multi-feature fusion matcher
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include "csv_util.h"

using namespace cv;
using namespace std;

struct ImageMatch {
    string filename;
    double distance;
    double colorDist;
    double textureDist;
    double dnnDist;
};

bool compareMatches(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

// Compute histogram intersection
double histogramIntersection(const vector<float>& h1, const vector<float>& h2) {
    double intersection = 0.0;
    for(size_t i = 0; i < h1.size(); i++) {
        intersection += min(h1[i], h2[i]);
    }
    return intersection;
}

// Compute cosine distance
double computeCosineDistance(const vector<float>& f1, const vector<float>& f2) {
    double dotProduct = 0.0, norm1 = 0.0, norm2 = 0.0;
    
    for(size_t i = 0; i < f1.size(); i++) {
        dotProduct += f1[i] * f2[i];
        norm1 += f1[i] * f1[i];
        norm2 += f2[i] * f2[i];
    }
    
    norm1 = sqrt(norm1);
    norm2 = sqrt(norm2);
    
    if(norm1 == 0.0 || norm2 == 0.0) return 1.0;
    
    return 1.0 - (dotProduct / (norm1 * norm2));
}

int main(int argc, char* argv[]) {
    if(argc < 2) {
        cout << "Usage: " << argv[0] << " <target_image_name> [num_matches]" << endl;
        cout << "Example: " << argv[0] << " pic.1072.jpg 5" << endl;
        return -1;
    }
    
    char* targetImageName = argv[1];
    int numMatches = (argc > 2) ? atoi(argv[2]) : 5;
    
    // Adaptive weights: emphasize DNN for semantic similarity,
    // but include color and texture for fine-grained matching
    double weightDNN = 0.5;      // Semantic understanding
    double weightColor = 0.25;   // Color similarity
    double weightTexture = 0.25; // Texture/pattern similarity
    
    cout << "========================================" << endl;
    cout << "CUSTOM MATCHER: Multi-Feature Fusion" << endl;
    cout << "========================================" << endl;
    cout << "Target: " << targetImageName << endl;
    cout << "Weights: DNN=" << weightDNN << ", Color=" << weightColor 
         << ", Texture=" << weightTexture << endl;
    cout << endl;
    
    // Load all feature databases
    vector<char*> filenamesRGB, filenamesTexture, filenamesDNN;
    vector<vector<float>> dataRGB, dataTexture, dataDNN;
    
    cout << "Loading feature databases..." << endl;
    
    if(read_image_data_csv((char*)"features_rgb.csv", filenamesRGB, dataRGB, 0) != 0) {
        cout << "Error: Cannot read features_rgb.csv" << endl;
        return -1;
    }
    
    if(read_image_data_csv((char*)"features_texture.csv", filenamesTexture, dataTexture, 0) != 0) {
        cout << "Error: Cannot read features_texture.csv" << endl;
        return -1;
    }
    
    if(read_image_data_csv((char*)"ResNet18_olym.csv", filenamesDNN, dataDNN, 0) != 0) {
        cout << "Error: Cannot read ResNet18_olym.csv" << endl;
        return -1;
    }
    
    cout << "Loaded " << filenamesRGB.size() << " images" << endl;
    
    // Find target image
    int targetIndex = -1;
    for(size_t i = 0; i < filenamesDNN.size(); i++) {
        if(strcmp(filenamesDNN[i], targetImageName) == 0) {
            targetIndex = i;
            break;
        }
    }
    
    if(targetIndex == -1) {
        cout << "Error: Target image not found" << endl;
        return -1;
    }
    
    // Compute distances
    vector<ImageMatch> matches;
    int colorHistSize = 512;  // 8^3 for RGB
    
    for(size_t i = 0; i < filenamesDNN.size(); i++) {
        ImageMatch match;
        match.filename = filenamesDNN[i];
        
        // 1. Color distance (RGB histogram intersection -> convert to distance)
        double colorIntersection = histogramIntersection(dataRGB[targetIndex], dataRGB[i]);
        match.colorDist = 1.0 - colorIntersection;
        
        // 2. Texture distance (from texture+color features)
        vector<float> tex1(dataTexture[targetIndex].begin() + colorHistSize, 
                          dataTexture[targetIndex].end());
        vector<float> tex2(dataTexture[i].begin() + colorHistSize, 
                          dataTexture[i].end());
        double textureIntersection = histogramIntersection(tex1, tex2);
        match.textureDist = 1.0 - textureIntersection;
        
        // 3. DNN distance (cosine)
        match.dnnDist = computeCosineDistance(dataDNN[targetIndex], dataDNN[i]);
        
        // Combined distance with adaptive weights
        match.distance = weightDNN * match.dnnDist + 
                        weightColor * match.colorDist + 
                        weightTexture * match.textureDist;
        
        matches.push_back(match);
    }
    
    // Sort by combined distance
    sort(matches.begin(), matches.end(), compareMatches);
    
    // Print top N matches
    cout << "\nTop " << numMatches << " MOST SIMILAR matches:" << endl;
    cout << "================================================" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename << endl;
        cout << "   Combined: " << matches[i].distance;
        cout << " (DNN: " << matches[i].dnnDist;
        cout << ", Color: " << matches[i].colorDist;
        cout << ", Texture: " << matches[i].textureDist << ")" << endl;
    }
    
    // Print bottom N (least similar) - useful for evaluation
    cout << "\nTop " << numMatches << " LEAST SIMILAR matches:" << endl;
    cout << "================================================" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        int idx = matches.size() - 1 - i;
        cout << (i+1) << ". " << matches[idx].filename << endl;
        cout << "   Combined: " << matches[idx].distance;
        cout << " (DNN: " << matches[idx].dnnDist;
        cout << ", Color: " << matches[idx].colorDist;
        cout << ", Texture: " << matches[idx].textureDist << ")" << endl;
    }
    
    cout << "\n========================================" << endl;
    
    // Cleanup
    for(size_t i = 0; i < filenamesRGB.size(); i++) delete[] filenamesRGB[i];
    for(size_t i = 0; i < filenamesTexture.size(); i++) delete[] filenamesTexture[i];
    for(size_t i = 0; i < filenamesDNN.size(); i++) delete[] filenamesDNN[i];
    
    return 0;
}