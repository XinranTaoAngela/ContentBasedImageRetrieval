// texture_color.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <cstring>
#include <cmath>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Compute RGB color histogram
vector<float> computeRGBHistogram(const Mat& img, int bins) {
    vector<float> histogram(bins * bins * bins, 0.0);
    
    for(int i = 0; i < img.rows; i++) {
        for(int j = 0; j < img.cols; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            
            int r_bin = min((pixel[2] * bins) / 256, bins - 1);
            int g_bin = min((pixel[1] * bins) / 256, bins - 1);
            int b_bin = min((pixel[0] * bins) / 256, bins - 1);
            
            histogram[r_bin * bins * bins + g_bin * bins + b_bin]++;
        }
    }
    
    // Normalize
    int totalPixels = img.rows * img.cols;
    for(float& val : histogram) {
        val /= totalPixels;
    }
    
    return histogram;
}

// Compute Sobel gradient magnitude histogram (texture feature)
vector<float> computeTextureHistogram(const Mat& img, int bins) {
    // Convert to grayscale
    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    
    // Compute Sobel gradients
    Mat sobelX, sobelY;
    Sobel(gray, sobelX, CV_16S, 1, 0, 3);  // dx
    Sobel(gray, sobelY, CV_16S, 0, 1, 3);  // dy
    
    // Compute gradient magnitude
    Mat magnitude(gray.size(), CV_32F);
    for(int i = 0; i < gray.rows; i++) {
        for(int j = 0; j < gray.cols; j++) {
            float gx = sobelX.at<short>(i, j);
            float gy = sobelY.at<short>(i, j);
            magnitude.at<float>(i, j) = sqrt(gx * gx + gy * gy);
        }
    }
    
    // Find max magnitude for normalization
    double minVal, maxVal;
    minMaxLoc(magnitude, &minVal, &maxVal);
    
    // Create histogram of gradient magnitudes
    vector<float> histogram(bins, 0.0);
    
    for(int i = 0; i < magnitude.rows; i++) {
        for(int j = 0; j < magnitude.cols; j++) {
            float mag = magnitude.at<float>(i, j);
            
            // Normalize to [0, 1] range
            float normalized = (maxVal > 0) ? (mag / maxVal) : 0;
            
            // Map to histogram bin
            int bin = min((int)(normalized * bins), bins - 1);
            histogram[bin]++;
        }
    }
    
    // Normalize histogram
    int totalPixels = magnitude.rows * magnitude.cols;
    for(float& val : histogram) {
        val /= totalPixels;
    }
    
    return histogram;
}

// Extract combined texture and color features
vector<float> extractTextureColorFeatures(const Mat& img, int colorBins, int textureBins) {
    vector<float> features;
    
    // Color histogram (RGB, 8 bins)
    vector<float> colorHist = computeRGBHistogram(img, colorBins);
    
    // Texture histogram (Sobel magnitude, 16 bins)
    vector<float> textureHist = computeTextureHistogram(img, textureBins);
    
    // Concatenate features
    features.insert(features.end(), colorHist.begin(), colorHist.end());
    features.insert(features.end(), textureHist.begin(), textureHist.end());
    
    return features;
}

// Compute histogram intersection
double histogramIntersection(const vector<float>& h1, const vector<float>& h2) {
    if(h1.size() != h2.size()) {
        cerr << "Error: Histograms have different sizes!" << endl;
        return -1;
    }
    
    double intersection = 0.0;
    for(size_t i = 0; i < h1.size(); i++) {
        intersection += min(h1[i], h2[i]);
    }
    
    return intersection;
}

// Compute combined texture-color distance with equal weighting
double computeTextureColorDistance(const vector<float>& f1, const vector<float>& f2,
                                   int colorBins, int textureBins) {
    int colorHistSize = colorBins * colorBins * colorBins;
    int textureHistSize = textureBins;
    
    // Extract color histograms
    vector<float> color1(f1.begin(), f1.begin() + colorHistSize);
    vector<float> color2(f2.begin(), f2.begin() + colorHistSize);
    
    // Extract texture histograms
    vector<float> texture1(f1.begin() + colorHistSize, f1.end());
    vector<float> texture2(f2.begin() + colorHistSize, f2.end());
    
    // Compute intersections
    double colorIntersection = histogramIntersection(color1, color2);
    double textureIntersection = histogramIntersection(texture1, texture2);
    
    // Equal weighting (0.5 each)
    double combinedDistance = 0.5 * colorIntersection + 0.5 * textureIntersection;
    
    return combinedDistance;
}

struct ImageMatch {
    string filename;
    double distance;
};

bool compareMatchesDescending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance > b.distance;
}

int main(int argc, char* argv[]) {
    if(argc < 4) {
        cout << "Usage: " << argv[0] << " <target_image> <feature_csv> <num_matches>" << endl;
        return -1;
    }
    
    char* targetFile = argv[1];
    char* csvFile = argv[2];
    int numMatches = atoi(argv[3]);
    
    int colorBins = 8;
    int textureBins = 16;
    
    // Read target image
    Mat targetImg = imread(targetFile);
    if(targetImg.empty()) {
        cout << "Cannot read target image: " << targetFile << endl;
        return -1;
    }
    
    // Extract target features
    vector<float> targetFeatures = extractTextureColorFeatures(targetImg, colorBins, textureBins);
    
    cout << "Using texture-color matching (Sobel magnitude + RGB histogram)" << endl;
    cout << "Color bins: " << colorBins << "^3 = " << (colorBins*colorBins*colorBins) << endl;
    cout << "Texture bins: " << textureBins << endl;
    cout << "Target feature vector size: " << targetFeatures.size() << endl;
    cout << "Weights: color=0.5, texture=0.5" << endl;
    
    // Read feature database from CSV
    vector<char*> filenames;
    vector<vector<float>> data;
    
    if(read_image_data_csv(csvFile, filenames, data, 0) != 0) {
        cout << "Error reading CSV file" << endl;
        return -1;
    }
    
    cout << "Loaded " << filenames.size() << " images from database" << endl;
    
    // Compute distances for all images
    vector<ImageMatch> matches;
    
    for(size_t i = 0; i < filenames.size(); i++) {
        double distance = computeTextureColorDistance(targetFeatures, data[i],
                                                      colorBins, textureBins);
        
        ImageMatch match;
        match.filename = filenames[i];
        match.distance = distance;
        matches.push_back(match);
    }
    
    // Sort matches (descending for intersection)
    sort(matches.begin(), matches.end(), compareMatchesDescending);
    
    // Print top N matches
    cout << "\nTop " << numMatches << " matches for " << targetFile << ":" << endl;
    cout << "================================================" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename 
             << " (intersection: " << matches[i].distance << ")" << endl;
    }
    
    // Clean up
    for(size_t i = 0; i < filenames.size(); i++) {
        delete[] filenames[i];
    }
    
    return 0;
}