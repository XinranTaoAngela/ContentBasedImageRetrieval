// deep_network_matcher.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cmath>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Compute Sum of Squared Differences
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

// Compute Euclidean (L2) distance
double computeEuclidean(const vector<float>& f1, const vector<float>& f2) {
    return sqrt(computeSSD(f1, f2));
}

// Compute Cosine Distance: d(v1, v2) = 1 - cos(theta)
double computeCosineDistance(const vector<float>& f1, const vector<float>& f2) {
    if(f1.size() != f2.size()) {
        cerr << "Error: Feature vectors have different sizes!" << endl;
        return -1;
    }
    
    // Compute dot product
    double dotProduct = 0.0;
    for(size_t i = 0; i < f1.size(); i++) {
        dotProduct += f1[i] * f2[i];
    }
    
    // Compute L2 norms
    double norm1 = 0.0, norm2 = 0.0;
    for(size_t i = 0; i < f1.size(); i++) {
        norm1 += f1[i] * f1[i];
        norm2 += f2[i] * f2[i];
    }
    norm1 = sqrt(norm1);
    norm2 = sqrt(norm2);
    
    // Avoid division by zero
    if(norm1 == 0.0 || norm2 == 0.0) {
        return 1.0;  // Maximum distance
    }
    
    // Cosine similarity = dot product / (norm1 * norm2)
    double cosineSimilarity = dotProduct / (norm1 * norm2);
    
    // Cosine distance = 1 - cosine similarity
    double cosineDistance = 1.0 - cosineSimilarity;
    
    return cosineDistance;
}

struct ImageMatch {
    string filename;
    double distance;
};

bool compareMatchesAscending(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

int main(int argc, char* argv[]) {
    if(argc < 5) {
        cout << "Usage: " << argv[0] << " <target_image_name> <feature_csv> <num_matches> <metric>" << endl;
        cout << "Metrics: ssd, cosine" << endl;
        cout << "Example: " << argv[0] << " pic.0893.jpg ResNet18_olym.csv 4 cosine" << endl;
        return -1;
    }
    
    char* targetImageName = argv[1];
    char* csvFile = argv[2];
    int numMatches = atoi(argv[3]);
    string metric = argv[4];
    
    if(metric != "ssd" && metric != "cosine") {
        cout << "Error: metric must be 'ssd' or 'cosine'" << endl;
        return -1;
    }
    
    // Read feature database from CSV
    vector<char*> filenames;
    vector<vector<float>> data;
    
    cout << "Reading deep network features from CSV..." << endl;
    if(read_image_data_csv(csvFile, filenames, data, 0) != 0) {
        cout << "Error reading CSV file" << endl;
        return -1;
    }
    
    cout << "Loaded " << filenames.size() << " images from database" << endl;
    
    // Find target image in the database
    int targetIndex = -1;
    for(size_t i = 0; i < filenames.size(); i++) {
        if(strcmp(filenames[i], targetImageName) == 0) {
            targetIndex = i;
            break;
        }
    }
    
    if(targetIndex == -1) {
        cout << "Error: Target image '" << targetImageName << "' not found in database" << endl;
        cout << "Make sure the filename matches exactly (e.g., 'pic.0893.jpg')" << endl;
        return -1;
    }
    
    vector<float> targetFeatures = data[targetIndex];
    
    cout << "Using deep network embedding (ResNet18)" << endl;
    cout << "Target image: " << targetImageName << endl;
    cout << "Feature vector size: " << targetFeatures.size() << endl;
    cout << "Distance metric: " << metric << endl;
    
    // Compute distances for all images
    vector<ImageMatch> matches;
    
    for(size_t i = 0; i < filenames.size(); i++) {
        double distance;
        
        if(metric == "ssd") {
            distance = computeSSD(targetFeatures, data[i]);
        } else {  // cosine
            distance = computeCosineDistance(targetFeatures, data[i]);
        }
        
        ImageMatch match;
        match.filename = filenames[i];
        match.distance = distance;
        matches.push_back(match);
    }
    
    // Sort matches (ascending for both SSD and cosine distance)
    sort(matches.begin(), matches.end(), compareMatchesAscending);
    
    // Print top N matches
    cout << "\nTop " << numMatches << " matches for " << targetImageName << ":" << endl;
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