// feature_extractor.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <dirent.h>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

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

int main(int argc, char* argv[]) {
    if(argc < 3) {
        cout << "Usage: " << argv[0] << " <image_directory> <output_csv_file>" << endl;
        return -1;
    }
    
    char* dirName = argv[1];
    char* csvFile = argv[2];
    
    // Open directory
    DIR* dirp = opendir(dirName);
    if(dirp == NULL) {
        cout << "Cannot open directory: " << dirName << endl;
        return -1;
    }
    
    int count = 0;
    struct dirent* dp;
    
    while((dp = readdir(dirp)) != NULL) {
        // Check if image file
        if(strstr(dp->d_name, ".jpg") || 
           strstr(dp->d_name, ".png") ||
           strstr(dp->d_name, ".ppm") ||
           strstr(dp->d_name, ".tif")) {
            
            // Build full path
            char filepath[512];
            strcpy(filepath, dirName);
            strcat(filepath, "/");
            strcat(filepath, dp->d_name);
            
            // Read image
            Mat img = imread(filepath);
            if(img.empty()) {
                cout << "Warning: Cannot read " << filepath << endl;
                continue;
            }
            
            // Extract features
            vector<float> features = extractBaselineFeature(img);
            
            // Write to CSV (reset file on first write)
            int reset = (count == 0) ? 1 : 0;
            append_image_data_csv(csvFile, dp->d_name, features, reset);
            
            count++;
            cout << "Processed: " << dp->d_name << endl;
        }
    }
    
    closedir(dirp);
    
    cout << "\nTotal images processed: " << count << endl;
    cout << "Features saved to: " << csvFile << endl;
    
    return 0;
}