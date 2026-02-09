// multi_histogram.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <dirent.h>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Compute RGB histogram for a given region of the image
vector<float> computeRGBHistogramRegion(const Mat& img, int startRow, int endRow, 
                                         int startCol, int endCol, int bins) {
    vector<float> histogram(bins * bins * bins, 0.0);
    
    int pixelCount = 0;
    for(int i = startRow; i < endRow && i < img.rows; i++) {
        for(int j = startCol; j < endCol && j < img.cols; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            
            int r_bin = min((pixel[2] * bins) / 256, bins - 1);
            int g_bin = min((pixel[1] * bins) / 256, bins - 1);
            int b_bin = min((pixel[0] * bins) / 256, bins - 1);
            
            histogram[r_bin * bins * bins + g_bin * bins + b_bin]++;
            pixelCount++;
        }
    }
    
    // Normalize histogram
    for(float& val : histogram) {
        if(pixelCount > 0) {
            val /= pixelCount;
        }
    }
    
    return histogram;
}

// Extract multi-histogram features: top and bottom halves
vector<float> extractMultiHistogram(const Mat& img, int bins) {
    vector<float> features;
    
    int midRow = img.rows / 2;
    
    // Top half histogram
    vector<float> topHist = computeRGBHistogramRegion(img, 0, midRow, 
                                                       0, img.cols, bins);
    
    // Bottom half histogram
    vector<float> bottomHist = computeRGBHistogramRegion(img, midRow, img.rows, 
                                                          0, img.cols, bins);
    
    // Concatenate histograms
    features.insert(features.end(), topHist.begin(), topHist.end());
    features.insert(features.end(), bottomHist.begin(), bottomHist.end());
    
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

// Compute multi-histogram distance with weighted averaging
double computeMultiHistogramDistance(const vector<float>& f1, const vector<float>& f2,
                                     double topWeight, double bottomWeight) {
    // Each histogram has bins^3 values
    // Feature vector is [topHist, bottomHist]
    
    int histSize = f1.size() / 2;  // Each region histogram size
    
    // Extract top and bottom histograms
    vector<float> top1(f1.begin(), f1.begin() + histSize);
    vector<float> top2(f2.begin(), f2.begin() + histSize);
    
    vector<float> bottom1(f1.begin() + histSize, f1.end());
    vector<float> bottom2(f2.begin() + histSize, f2.end());
    
    // Compute intersection for each region
    double topIntersection = histogramIntersection(top1, top2);
    double bottomIntersection = histogramIntersection(bottom1, bottom2);
    
    // Weighted average
    double totalWeight = topWeight + bottomWeight;
    double weightedIntersection = (topWeight * topIntersection + 
                                   bottomWeight * bottomIntersection) / totalWeight;
    
    return weightedIntersection;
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
    
    // Weights for top and bottom histograms (equal weighting)
    double topWeight = 0.5;
    double bottomWeight = 0.5;
    
    // Read target image
    Mat targetImg = imread(targetFile);
    if(targetImg.empty()) {
        cout << "Cannot read target image: " << targetFile << endl;
        return -1;
    }
    
    // Extract target features (8 bins, top/bottom split)
    vector<float> targetFeatures = extractMultiHistogram(targetImg, 8);
    
    cout << "Using multi-histogram matching (top/bottom halves, 8 bins RGB)" << endl;
    cout << "Target feature vector size: " << targetFeatures.size() << endl;
    cout << "Weights: top=" << topWeight << ", bottom=" << bottomWeight << endl;
    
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
        double distance = computeMultiHistogramDistance(targetFeatures, data[i],
                                                        topWeight, bottomWeight);
        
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