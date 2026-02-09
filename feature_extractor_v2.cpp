// feature_extractor_v2.cpp
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <dirent.h>
#include <cstring>
#include "csv_util.h"

using namespace cv;
using namespace std;

vector<float> extractBaselineFeature(const Mat& img) {
    vector<float> feature;
    int centerX = img.cols / 2;
    int centerY = img.rows / 2;
    
    for(int i = centerY - 3; i <= centerY + 3; i++) {
        for(int j = centerX - 3; j <= centerX + 3; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            feature.push_back(pixel[0]);
            feature.push_back(pixel[1]);
            feature.push_back(pixel[2]);
        }
    }
    return feature;
}

vector<float> computeRGHistogram(const Mat& img, int bins) {
    vector<float> histogram(bins * bins, 0.0);
    
    for(int i = 0; i < img.rows; i++) {
        for(int j = 0; j < img.cols; j++) {
            Vec3b pixel = img.at<Vec3b>(i, j);
            float b = pixel[0], g = pixel[1], r = pixel[2];
            float sum = r + g + b;
            
            if(sum == 0) continue;
            
            float r_norm = r / sum;
            float g_norm = g / sum;
            
            int r_bin = min((int)(r_norm * bins), bins - 1);
            int g_bin = min((int)(g_norm * bins), bins - 1);
            
            histogram[r_bin * bins + g_bin]++;
        }
    }
    
    int totalPixels = img.rows * img.cols;
    for(float& val : histogram) {
        val /= totalPixels;
    }
    
    return histogram;
}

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
    
    int totalPixels = img.rows * img.cols;
    for(float& val : histogram) {
        val /= totalPixels;
    }
    
    return histogram;
}

int main(int argc, char* argv[]) {
    if(argc < 4) {
        cout << "Usage: " << argv[0] << " <image_directory> <output_csv> <method>" << endl;
        cout << "Methods: baseline, rg_histogram, rgb_histogram" << endl;
        return -1;
    }
    
    char* dirName = argv[1];
    char* csvFile = argv[2];
    string method = argv[3];
    
    DIR* dirp = opendir(dirName);
    if(dirp == NULL) {
        cout << "Cannot open directory: " << dirName << endl;
        return -1;
    }
    
    int count = 0;
    struct dirent* dp;
    
    while((dp = readdir(dirp)) != NULL) {
        if(strstr(dp->d_name, ".jpg") || strstr(dp->d_name, ".png")) {
            char filepath[512];
            strcpy(filepath, dirName);
            strcat(filepath, "/");
            strcat(filepath, dp->d_name);
            
            Mat img = imread(filepath);
            if(img.empty()) continue;
            
            vector<float> features;
            if(method == "baseline") {
                features = extractBaselineFeature(img);
            } else if(method == "rg_histogram") {
                features = computeRGHistogram(img, 16);
            } else if(method == "rgb_histogram") {
                features = computeRGBHistogram(img, 8);
            }
            
            int reset = (count == 0) ? 1 : 0;
            append_image_data_csv(csvFile, dp->d_name, features, reset);
            
            count++;
            cout << "Processed: " << dp->d_name << endl;
        }
    }
    
    closedir(dirp);
    cout << "\nTotal images processed: " << count << endl;
    
    return 0;
}