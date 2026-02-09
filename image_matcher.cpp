// image_matcher.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Structure to hold image filename and its distance
struct ImageMatch {
    string filename;
    double distance;
};

// Extract 7x7 center feature vector
vector<float> extractBaselineFeature(const Mat& img) {
    vector<float> feature;
    
    // Get center coordinates
    int centerX = img.cols / 2;
    int centerY = img.rows / 2;
    
    // Extract 7x7 region from center (3 pixels in each direction)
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

// Compute Sum of Squared Differences (SSD)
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

// Comparison function for sorting
bool compareMatches(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

int main(int argc, char* argv[]) {
    if(argc < 4) {
        cout << "Usage: " << argv[0] << " <target_image> <feature_csv_file> <num_matches>" << endl;
        return -1;
    }
    
    char* targetFile = argv[1];
    char* csvFile = argv[2];
    int numMatches = atoi(argv[3]);
    
    // Read target image
    Mat targetImg = imread(targetFile);
    if(targetImg.empty()) {
        cout << "Cannot read target image: " << targetFile << endl;
        return -1;
    }
    
    // Extract target features
    vector<float> targetFeatures = extractBaselineFeature(targetImg);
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
    for(size_t i = 0; i < filenames.size(); i++) {
        double distance = computeSSD(targetFeatures, data[i]);
        
        ImageMatch match;
        match.filename = filenames[i];
        match.distance = distance;
        matches.push_back(match);
    }
    
    // Sort matches by distance (ascending)
    sort(matches.begin(), matches.end(), compareMatches);
    
    // Print top N matches
    cout << "\nTop " << numMatches << " matches for " << targetFile << ":" << endl;
    cout << "================================================" << endl;
    for(int i = 0; i < numMatches && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename 
             << " (distance: " << matches[i].distance << ")" << endl;
    }
    
    // Clean up
    for(size_t i = 0; i < filenames.size(); i++) {
        delete[] filenames[i];
    }
    
    return 0;
}