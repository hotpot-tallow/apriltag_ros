// The node has no header of its own.
#include "../src/AprilTagNode.cpp"
#include <chrono>
#include <cstdlib>
#include <gtest/gtest.h>
#include <tf2_msgs/msg/tf_message.hpp>

namespace
{
using Detections = apriltag_msgs::msg::AprilTagDetectionArray;

// Pastes a rendered tag into the image, with whole pixels per cell and a white margin around it.
void paste(cv::Mat& image, const std::string& name, const int id, const int cell, const int x, const int y)
{
    apriltag_family_t* family = tag_fun.at(name).first();
    image_u8_t* tag = apriltag_to_image(family, id);
    for(int v = 0; v < tag->height * cell; v++) {
        for(int u = 0; u < tag->width * cell; u++) {
            image.at<uint8_t>(y + v, x + u) = tag->buf[v / cell * tag->stride + u / cell];
        }
    }
    image_u8_destroy(tag);
    tag_fun.at(name).second(family);
}

struct Result
{
    std::map<std::string, double> depth; // of every published frame
    std::vector<std::string> detections;
};

// Shows the node one image with ID 0 of both families and ID 1 of 36h11.
Result detect(const std::vector<rclcpp::Parameter>& parameters)
{
    std::vector<rclcpp::Parameter> all{
        {"families", std::vector<std::string>{"Custom48h12", "36h11"}},
        {"family_max_codes", std::vector<int64_t>{10, 10}},
        {"tag.ids", std::vector<int64_t>{0, 1}},
        {"tag.frames", std::vector<std::string>{"landing_tag_outer", "landing_tag_inner"}},
        {"tag.sizes", std::vector<double>{0.30, 0.08}},
        {"detector.decimate", 1.0}};
    all.insert(all.end(), parameters.begin(), parameters.end());
    const auto node = std::make_shared<AprilTagNode>(rclcpp::NodeOptions().parameter_overrides(all));
    const auto stub = std::make_shared<rclcpp::Node>("april_tag_stub");
    const auto image_pub = stub->create_publisher<sensor_msgs::msg::Image>("image_rect", rclcpp::SensorDataQoS());
    const auto info_pub = stub->create_publisher<sensor_msgs::msg::CameraInfo>("camera_info", rclcpp::SensorDataQoS());

    Result result;
    bool done = false;
    const auto tf_sub = stub->create_subscription<tf2_msgs::msg::TFMessage>("/tf", 10, [&](const tf2_msgs::msg::TFMessage& msg) {
        for(const auto& tf : msg.transforms) { result.depth[tf.child_frame_id] = tf.transform.translation.z; }
    });
    const auto detection_sub = stub->create_subscription<Detections>("detections", 1, [&](const Detections& msg) {
        for(const auto& detection : msg.detections) { result.detections.push_back(detection.family + ":" + std::to_string(detection.id)); }
        done = true;
    });

    cv::Mat image(480, 960, CV_8UC1, cv::Scalar(255));
    paste(image, "Custom48h12", 0, 20, 40, 120);
    paste(image, "36h11", 0, 20, 360, 120);
    paste(image, "36h11", 1, 20, 680, 120);
    std_msgs::msg::Header header;
    header.frame_id = "camera_link";
    header.stamp.sec = 1;
    sensor_msgs::msg::CameraInfo info;
    info.header = header;
    info.width = 960;
    info.height = 480;
    info.p = {600, 0, 480, 0, 0, 600, 240, 0, 0, 0, 1, 0};
    const auto message = cv_bridge::CvImage(header, "mono8", image).toImageMsg();

    rclcpp::executors::SingleThreadedExecutor executor;
    executor.add_node(node);
    executor.add_node(stub);
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while(!done && std::chrono::steady_clock::now() < until) {
        if(image_pub->get_subscription_count() && info_pub->get_subscription_count() && node->count_subscribers("/tf")) {
            image_pub->publish(*message);
            info_pub->publish(info);
        }
        for(int i = 0; i < 20 && !done; i++) { executor.spin_once(std::chrono::milliseconds(10)); }
    }
    for(int i = 0; i < 20; i++) { executor.spin_once(std::chrono::milliseconds(5)); }
    EXPECT_TRUE(done);
    return result;
}

bool has(const Result& result, const std::string& tag)
{
    return std::count(result.detections.begin(), result.detections.end(), tag) > 0;
}
} // namespace

TEST(AprilTagNode, TheOtherFamilyDoesNotBecomeTheOuterTag)
{
    const Result result = detect({{"tag.families", std::vector<std::string>{"Custom48h12", "36h11"}}});
    EXPECT_TRUE(has(result, "tagCustom48h12:0"));
    EXPECT_TRUE(has(result, "tag36h11:1"));
    EXPECT_FALSE(has(result, "tag36h11:0"));
    ASSERT_EQ(result.depth.size(), 2u);
    // size * focal length / edge length in pixels, 6 and 8 cells of 20 px
    EXPECT_NEAR(result.depth.at("landing_tag_outer"), 0.30 * 600 / 120, 0.03);
    EXPECT_NEAR(result.depth.at("landing_tag_inner"), 0.08 * 600 / 160, 0.01);
}

TEST(AprilTagNode, WithoutFamiliesTheOldMatchingStays)
{
    const Result result = detect({});
    EXPECT_TRUE(has(result, "tagCustom48h12:0"));
    EXPECT_TRUE(has(result, "tag36h11:0"));
    EXPECT_TRUE(has(result, "tag36h11:1"));
}

TEST(AprilTagNode, ALowDecisionMarginPublishesNothing)
{
    const Result result = detect({{"min_decision_margin", 1.0e6}});
    EXPECT_TRUE(result.detections.empty());
    EXPECT_TRUE(result.depth.empty());
}

TEST(AprilTagNode, AnImpossibleConfigurationDoesNotStart)
{
    const auto start = [](const std::vector<rclcpp::Parameter>& parameters) {
        return std::make_shared<AprilTagNode>(rclcpp::NodeOptions().parameter_overrides(parameters));
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    EXPECT_ANY_THROW(start({{"min_decision_margin", nan}}));
    EXPECT_ANY_THROW(start({{"size", 0.0}}));
    EXPECT_ANY_THROW(start({{"family_max_codes", std::vector<int64_t>{2}}, {"tag.ids", std::vector<int64_t>{2}}, {"tag.frames", std::vector<std::string>{"a"}}}));
    const auto node = start({{"min_decision_margin", 5.0}});
    EXPECT_FALSE(node->set_parameter({"min_decision_margin", nan}).successful);
    EXPECT_DOUBLE_EQ(node->get_parameter("min_decision_margin").as_double(), 5.0);
}

int main(int argc, char** argv)
{
    // nothing outside this process may see these nodes
    setenv("ROS_AUTOMATIC_DISCOVERY_RANGE", "OFF", 1);
    unsetenv("ROS_STATIC_PEERS");
    ::testing::InitGoogleTest(&argc, argv);
    rclcpp::init(argc, argv);
    const int result = RUN_ALL_TESTS();
    rclcpp::shutdown();
    return result;
}
