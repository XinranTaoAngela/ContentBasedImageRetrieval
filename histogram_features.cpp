// histogram_features.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Extract baseline 7x7 center feature (from previous task)
vector<float> extractBaselineFeature(const Mat& img) {
    vector<float> feature;
    int centerX = img.cols / 2;
    int centerY = img.rows / 2;
    
    for(int i = centerY - 3; i <= centerY + 3; i++) {
        for(int j = centerX - 3; j <= centerX + 3; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            feature.push_back(pixel[0]); // B
            feature.push_back(pixel[1]); // G
            feature.push_back(pixel[2]); // R
        }
    }
    return feature;
}

// Compute 2D RG chromaticity histogram
vector<float> computeRGHistogram(const Mat& img, int bins) {
    vector<float> histogram;
    
    // Initialize histogram with zeros
    int totalBins = bins * bins;
    histogram.resize(totalBins, 0.0);
    
    // Compute rg chromaticity histogram
    for(int i = 0; i < img.rows; i++) {
        for(int j = 0; j < img.cols; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            
            float b = pixel[0];
            float g = pixel[1];
            float r = pixel[2];
            
            // Compute sum to avoid division by zero
            float sum = r + g + b;
            if(sum == 0) continue;
            
            // Compute rg chromaticity
            float r_norm = r / sum;
            float g_norm = g / sum;
            
            // Map to histogram bins
            int r_bin = (int)(r_norm * bins);
            int g_bin = (int)(g_norm * bins);
            
            // Clamp to valid range
            if(r_bin >= bins) r_bin = bins - 1;
            if(g_bin >= bins) g_bin = bins - 1;
            
            // Increment histogram bin
            int bin_index = r_bin * bins + g_bin;
            histogram[bin_index]++;
        }
    }
    
    // Normalize histogram
    int totalPixels = img.rows * img.cols;
    for(int i = 0; i < histogram.size(); i++) {
        histogram[i] /= totalPixels;
    }
    
    return histogram;
}

// Compute 3D RGB histogram
vector<float> computeRGBHistogram(const Mat& img, int bins) {
    vector<float> histogram;
    
    // Initialize histogram with zeros
    int totalBins = bins * bins * bins;
    histogram.resize(totalBins, 0.0);
    
    // Compute RGB histogram
    for(int i = 0; i < img.rows; i++) {
        for(int j = 0; j < img.cols; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            
            int b = pixel[0];
            int g = pixel[1];
            int r = pixel[2];
            
            // Map to histogram bins
            int r_bin = (r * bins) / 256;
            int g_bin = (g * bins) / 256;
            int b_bin = (b * bins) / 256;
            
            // Clamp to valid range
            if(r_bin >= bins) r_bin = bins - 1;
            if(g_bin >= bins) g_bin = bins - 1;
            if(b_bin >= bins) b_bin = bins - 1;
            
            // Increment histogram bin
            int bin_index = r_bin * bins * bins + g_bin * bins + b_bin;
            histogram[bin_index]++;
        }
    }
    
    // Normalize histogram
    int totalPixels = img.rows * img.cols;
    for(int i = 0; i < histogram.size(); i++) {
        histogram[i] /= totalPixels;
    }
    
    return histogram;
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

// Compute SSD (from baseline)
double computeSSD(const vector<float>& f1, const vector<float>& f2) {
    if(f1.size() != f2.size()) {
        cerr << "Error: Feature vectors have different sizes!" << endl;
        return -1;
    }
    
    double ssd = 0.0;
    for(size_t i = 0; i < f1.size(); i++) {
        double diff = f1[i] - f2[i];
        ssd += diff * diff;
    }
    return ssd;
}

// Structure to hold image filename and its distance
struct ImageMatch {
    string filename;
    double distance;
};

// Comparison function for sorting (ascending for SSD, descending for intersection)
bool compareMatchesAscending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

bool compareMatchesDescending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance > b.distance;
}

int main(int argc, char* argv[]) {
    if(argc < 5) {
        cout << "Usage: " << argv[0] << " <target_image> <feature_csv> <num_matches> <method>" << endl;
        cout << "Methods: baseline, rg_histogram, rgb_histogram" << endl;
        return -1;
    }
    
    char* targetFile = argv[1];
    char* csvFile = argv[2];
    int numMatches = atoi(argv[3]);
    string method = argv[4];
    
    // Read target image
    Mat targetImg = imread(targetFile);
    if(targetImg.empty()) {
        cout << "Cannot read target image: " << targetFile << endl;
        return -1;
    }
    
    // Extract target features based on method
    vector<float> targetFeatures;
    if(method == "baseline") {
        targetFeatures = extractBaselineFeature(targetImg);
        cout << "Using baseline matching (7x7 center, SSD)" << endl;
    }
    else if(method == "rg_histogram") {
        targetFeatures = computeRGHistogram(targetImg, 16);
        cout << "Using RG chromaticity histogram (16 bins, intersection)" << endl;
    }
    else if(method == "rgb_histogram") {
        targetFeatures = computeRGBHistogram(targetImg, 8);
        cout << "Using RGB histogram (8 bins, intersection)" << endl;
    }
    else {
        cout << "Unknown method: " << method << endl;
        return -1;
    }
    
    cout << "Target feature vector size: " << targetFeatures.size() << endl;
    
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
    bool useIntersection = (method == "rg_histogram" || method == "rgb_histogram");
    
    for(size_t i = 0; i < filenames.size(); i++) {
        double distance;
        
        if(useIntersection) {
            distance = histogramIntersection(targetFeatures, data[i]);
        } else {
            distance = computeSSD(targetFeatures, data[i]);
        }
        
        ImageMatch match;
        match.filename = filenames[i];
        match.distance = distance;
        matches.push_back(match);
    }
    
    // Sort matches (ascending for SSD, descending for intersection)
    if(useIntersection) {
        sort(matches.begin(), matches.end(), compareMatchesDescending);
    } else {
        sort(matches.begin(), matches.end(), compareMatchesAscending);
    }
    
    // Print top N matches
    cout << "\nTop " << numMatches << " matches for " << targetFile << ":" << endl;
    cout << "================================================" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename;
        if(useIntersection) {
            cout << " (intersection: " << matches[i].distance << ")";
        } else {
            cout << " (distance: " << matches[i].distance << ")";
        }
        cout << endl;
    }
    
    // Clean up
    for(size_t i = 0; i < filenames.size(); i++) {
        delete[] filenames[i];
    }
    
    return 0;
}