// feature_extractor_multi.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <dirent.h>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

// Compute RGB histogram for a given region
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
    
    // Normalize
    for(float& val : histogram) {
        if(pixelCount > 0) {
            val /= pixelCount;
        }
    }
    
    return histogram;
}

// Extract multi-histogram features
vector<float> extractMultiHistogram(const Mat& img, int bins) {
    vector<float> features;
    
    int midRow = img.rows / 2;
    
    // Top half
    vector<float> topHist = computeRGBHistogramRegion(img, 0, midRow, 
                                                       0, img.cols, bins);
    
    // Bottom half
    vector<float> bottomHist = computeRGBHistogramRegion(img, midRow, img.rows, 
                                                          0, img.cols, bins);
    
    // Concatenate
    features.insert(features.end(), topHist.begin(), topHist.end());
    features.insert(features.end(), bottomHist.begin(), bottomHist.end());
    
    return features;
}

int main(int argc, char* argv[]) {
    if(argc < 3) {
        cout << "Usage: " << argv[0] << " <image_directory> <output_csv>" << endl;
        return -1;
    }
    
    char* dirName = argv[1];
    char* csvFile = argv[2];
    
    DIR* dirp = opendir(dirName);
    if(dirp == NULL) {
        cout << "Cannot open directory: " << dirName << endl;
        return -1;
    }
    
    int count = 0;
    struct dirent* dp;
    
    cout << "Extracting multi-histogram features (top/bottom halves, 8 bins RGB)..." << endl;
    
    while((dp = readdir(dirp)) != NULL) {
        if(strstr(dp->d_name, ".jpg") || strstr(dp->d_name, ".png")) {
            char filepath[512];
            strcpy(filepath, dirName);
            strcat(filepath, "/");
            strcat(filepath, dp->d_name);
            
            Mat img = imread(filepath);
            if(img.empty()) continue;
            
            // Extract multi-histogram features (8 bins)
            vector<float> features = extractMultiHistogram(img, 8);
            
            int reset = (count == 0) ? 1 : 0;
            append_image_data_csv(csvFile, dp->d_name, features, reset);
            
            count++;
            cout << "Processed: " << dp->d_name << endl;
        }
    }
    
    closedir(dirp);
    cout << "\nTotal images processed: " << count << endl;
    cout << "Feature vector size: " << (8*8*8*2) << " (top + bottom histograms)" << endl;
    
    return 0;
}