// compare_methods.cpp
// Quick comparison tool to run multiple methods on a target image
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
};

bool compareMatchesAscending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

bool compareMatchesDescending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance > b.distance;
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
    double dotProduct = 0.0;
    for(size_t i = 0; i < f1.size(); i++) {
        dotProduct += f1[i] * f2[i];
    }
    
    double norm1 = 0.0, norm2 = 0.0;
    for(size_t i = 0; i < f1.size(); i++) {
        norm1 += f1[i] * f1[i];
        norm2 += f2[i] * f2[i];
    }
    norm1 = sqrt(norm1);
    norm2 = sqrt(norm2);
    
    if(norm1 == 0.0 || norm2 == 0.0) return 1.0;
    
    double cosineSimilarity = dotProduct / (norm1 * norm2);
    return 1.0 - cosineSimilarity;
}

void printTopMatches(const string& methodName, const vector<ImageMatch>& matches, int numMatches) {
    cout << "\n" << methodName << ":" << endl;
    cout << "----------------------------------------" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename 
             << " (distance: " << matches[i].distance << ")" << endl;
    }
}

int main(int argc, char* argv[]) {
    if(argc < 2) {
        cout << "Usage: " << argv[0] << " <target_image_name>" << endl;
        cout << "Example: " << argv[0] << " pic.1072.jpg" << endl;
        return -1;
    }
    
    char* targetImageName = argv[1];
    int numMatches = 3;  // Show top 3 matches
    
    cout << "========================================" << endl;
    cout << "COMPARISON: " << targetImageName << endl;
    cout << "========================================" << endl;
    
    // Method 1: RGB Histogram
    {
        vector<char*> filenames;
        vector<vector<float>> data;
        
        if(read_image_data_csv((char*)"features_rgb.csv", filenames, data, 0) == 0) {
            int targetIndex = -1;
            for(size_t i = 0; i < filenames.size(); i++) {
                if(strcmp(filenames[i], targetImageName) == 0) {
                    targetIndex = i;
                    break;
                }
            }
            
            if(targetIndex != -1) {
                vector<ImageMatch> matches;
                for(size_t i = 0; i < filenames.size(); i++) {
                    ImageMatch match;
                    match.filename = filenames[i];
                    match.distance = histogramIntersection(data[targetIndex], data[i]);
                    matches.push_back(match);
                }
                sort(matches.begin(), matches.end(), compareMatchesDescending);
                printTopMatches("RGB Histogram (8 bins)", matches, numMatches);
            }
            
            for(size_t i = 0; i < filenames.size(); i++) delete[] filenames[i];
        }
    }
    
    // Method 2: Texture + Color
    {
        vector<char*> filenames;
        vector<vector<float>> data;
        
        if(read_image_data_csv((char*)"features_texture.csv", filenames, data, 0) == 0) {
            int targetIndex = -1;
            for(size_t i = 0; i < filenames.size(); i++) {
                if(strcmp(filenames[i], targetImageName) == 0) {
                    targetIndex = i;
                    break;
                }
            }
            
            if(targetIndex != -1) {
                vector<ImageMatch> matches;
                int colorHistSize = 512;  // 8^3
                
                for(size_t i = 0; i < filenames.size(); i++) {
                    vector<float> color1(data[targetIndex].begin(), 
                                        data[targetIndex].begin() + colorHistSize);
                    vector<float> color2(data[i].begin(), 
                                        data[i].begin() + colorHistSize);
                    vector<float> texture1(data[targetIndex].begin() + colorHistSize, 
                                          data[targetIndex].end());
                    vector<float> texture2(data[i].begin() + colorHistSize, 
                                          data[i].end());
                    
                    double colorInt = histogramIntersection(color1, color2);
                    double textureInt = histogramIntersection(texture1, texture2);
                    
                    ImageMatch match;
                    match.filename = filenames[i];
                    match.distance = 0.5 * colorInt + 0.5 * textureInt;
                    matches.push_back(match);
                }
                sort(matches.begin(), matches.end(), compareMatchesDescending);
                printTopMatches("Texture + Color (Sobel + RGB)", matches, numMatches);
            }
            
            for(size_t i = 0; i < filenames.size(); i++) delete[] filenames[i];
        }
    }
    
    // Method 3: DNN Embedding (Cosine)
    {
        vector<char*> filenames;
        vector<vector<float>> data;
        
        if(read_image_data_csv((char*)"ResNet18_olym.csv", filenames, data, 0) == 0) {
            int targetIndex = -1;
            for(size_t i = 0; i < filenames.size(); i++) {
                if(strcmp(filenames[i], targetImageName) == 0) {
                    targetIndex = i;
                    break;
                }
            }
            
            if(targetIndex != -1) {
                vector<ImageMatch> matches;
                for(size_t i = 0; i < filenames.size(); i++) {
                    ImageMatch match;
                    match.filename = filenames[i];
                    match.distance = computeCosineDistance(data[targetIndex], data[i]);
                    matches.push_back(match);
                }
                sort(matches.begin(), matches.end(), compareMatchesAscending);
                printTopMatches("DNN Embedding (ResNet18, Cosine)", matches, numMatches);
            }
            
            for(size_t i = 0; i < filenames.size(); i++) delete[] filenames[i];
        }
    }
    
    cout << "\n========================================" << endl;
    
    return 0;
}