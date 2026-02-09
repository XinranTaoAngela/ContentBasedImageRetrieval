// interactive_search.cpp
// Extension: Interactive query tool with quick comparison
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <algorithm>
#include <fstream>
#include "csv_util.h"

using namespace cv;
using namespace std;

struct ImageMatch {
    string filename;
    double distance;
};

bool compareMatches(const ImageMatch& a, const ImageMatch& b) {
    return a.distance < b.distance;
}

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

void searchAndDisplay(const string& targetName, 
                     vector<char*>& filenames, 
                     vector<vector<float>>& data,
                     int numResults) {
    
    int targetIndex = -1;
    for(size_t i = 0; i < filenames.size(); i++) {
        if(strcmp(filenames[i], targetName.c_str()) == 0) {
            targetIndex = i;
            break;
        }
    }
    
    if(targetIndex == -1) {
        cout << "Image not found: " << targetName << endl;
        return;
    }
    
    vector<ImageMatch> matches;
    for(size_t i = 0; i < filenames.size(); i++) {
        ImageMatch match;
        match.filename = filenames[i];
        match.distance = computeCosineDistance(data[targetIndex], data[i]);
        matches.push_back(match);
    }
    
    sort(matches.begin(), matches.end(), compareMatches);
    
    cout << "\nTop " << numResults << " matches for " << targetName << ":" << endl;
    cout << "-----------------------------------" << endl;
    for(int i = 0; i < numResults && i < matches.size(); i++) {
        cout << (i+1) << ". " << matches[i].filename 
             << " (" << matches[i].distance << ")" << endl;
    }
}

int main() {
    cout << "========================================" << endl;
    cout << "Interactive Image Search Tool" << endl;
    cout << "========================================" << endl;
    
    // Load DNN features
    vector<char*> filenames;
    vector<vector<float>> data;
    
    cout << "Loading ResNet18 features..." << endl;
    if(read_image_data_csv((char*)"ResNet18_olym.csv", filenames, data, 0) != 0) {
        cout << "Error loading features" << endl;
        return -1;
    }
    cout << "Loaded " << filenames.size() << " images" << endl;
    
    while(true) {
        cout << "\n========================================" << endl;
        cout << "Enter image name (or 'quit' to exit): ";
        string imageName;
        getline(cin, imageName);
        
        if(imageName == "quit" || imageName == "q" || imageName == "exit") {
            break;
        }
        
        if(imageName.empty()) continue;
        
        cout << "Number of results (default 5): ";
        string numStr;
        getline(cin, numStr);
        int numResults = numStr.empty() ? 5 : atoi(numStr.c_str());
        
        searchAndDisplay(imageName, filenames, data, numResults);
    }
    
    // Cleanup
    for(size_t i = 0; i < filenames.size(); i++) {
        delete[] filenames[i];
    }
    
    cout << "\nGoodbye!" << endl;
    return 0;
}