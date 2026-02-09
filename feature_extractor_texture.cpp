// feature_extractor_texture.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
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

// Compute Sobel gradient magnitude histogram
vector<float> computeTextureHistogram(const Mat& img, int bins) {
    // Convert to grayscale
    Mat gray;
    cvtColor(img, gray, COLOR_BGR2GRAY);
    
    // Compute Sobel gradients
    Mat sobelX, sobelY;
    Sobel(gray, sobelX, CV_16S, 1, 0, 3);
    Sobel(gray, sobelY, CV_16S, 0, 1, 3);
    
    // Compute gradient magnitude
    Mat magnitude(gray.size(), CV_32F);
    for(int i = 0; i < gray.rows; i++) {
        for(int j = 0; j < gray.cols; j++) {
            float gx = sobelX.at<short>(i, j);
            float gy = sobelY.at<short>(i, j);
            magnitude.at<float>(i, j) = sqrt(gx * gx + gy * gy);
        }
    }
    
    // Find max magnitude
    double minVal, maxVal;
    minMaxLoc(magnitude, &minVal, &maxVal);
    
    // Create histogram
    vector<float> histogram(bins, 0.0);
    
    for(int i = 0; i < magnitude.rows; i++) {
        for(int j = 0; j < magnitude.cols; j++) {
            float mag = magnitude.at<float>(i, j);
            float normalized = (maxVal > 0) ? (mag / maxVal) : 0;
            int bin = min((int)(normalized * bins), bins - 1);
            histogram[bin]++;
        }
    }
    
    // Normalize
    int totalPixels = magnitude.rows * magnitude.cols;
    for(float& val : histogram) {
        val /= totalPixels;
    }
    
    return histogram;
}

// Extract combined features
vector<float> extractTextureColorFeatures(const Mat& img, int colorBins, int textureBins) {
    vector<float> features;
    
    vector<float> colorHist = computeRGBHistogram(img, colorBins);
    vector<float> textureHist = computeTextureHistogram(img, textureBins);
    
    features.insert(features.end(), colorHist.begin(), colorHist.end());
    features.insert(features.end(), textureHist.begin(), textureHist.end());
    
    return features;
}

int main(int argc, char* argv[]) {
    if(argc < 3) {
        cout << "Usage: " << argv[0] << " <image_directory> <output_csv>" << endl;
        return -1;
    }
    
    char* dirName = argv[1];
    char* csvFile = argv[2];
    
    int colorBins = 8;
    int textureBins = 16;
    
    DIR* dirp = opendir(dirName);
    if(dirp == NULL) {
        cout << "Cannot open directory: " << dirName << endl;
        return -1;
    }
    
    int count = 0;
    struct dirent* dp;
    
    cout << "Extracting texture-color features..." << endl;
    cout << "Color: RGB histogram (" << colorBins << " bins per channel)" << endl;
    cout << "Texture: Sobel magnitude histogram (" << textureBins << " bins)" << endl;
    
    while((dp = readdir(dirp)) != NULL) {
        if(strstr(dp->d_name, ".jpg") || strstr(dp->d_name, ".png")) {
            char filepath[512];
            strcpy(filepath, dirName);
            strcat(filepath, "/");
            strcat(filepath, dp->d_name);
            
            Mat img = imread(filepath);
            if(img.empty()) continue;
            
            vector<float> features = extractTextureColorFeatures(img, colorBins, textureBins);
            
            int reset = (count == 0) ? 1 : 0;
            append_image_data_csv(csvFile, dp->d_name, features, reset);
            
            count++;
            cout << "Processed: " << dp->d_name << endl;
        }
    }
    
    closedir(dirp);
    
    int totalFeatures = colorBins * colorBins * colorBins + textureBins;
    cout << "\nTotal images processed: " << count << endl;
    cout << "Feature vector size: " << totalFeatures << " (color: " 
         << (colorBins*colorBins*colorBins) << " + texture: " << textureBins << ")" << endl;
    
    return 0;
}