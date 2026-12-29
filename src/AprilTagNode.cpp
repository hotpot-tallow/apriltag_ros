// ros
#include "pose_estimation.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <apriltag_msgs/msg/april_tag_detection.hpp>
#include <apriltag_msgs/msg/april_tag_detection_array.hpp>
#ifdef cv_bridge_HPP
#include <cv_bridge/cv_bridge.hpp>
#else
#include <cv_bridge/cv_bridge.h>
#endif
#include <image_transport/camera_subscriber.hpp>
#include <image_transport/image_transport.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/transform_broadcaster.h>
#include <vector>

// apriltag
#include "tag_functions.hpp"
#include "tag_registry.hpp"
#include <apriltag.h>


#define IF(N, V) \
    if(assign_check(parameter, N, V)) continue;

template<typename T>
void assign(const rclcpp::Parameter& parameter, T& var)
{
    var = parameter.get_value<T>();
}

template<typename T>
void assign(const rclcpp::Parameter& parameter, std::atomic<T>& var)
{
    var = parameter.get_value<T>();
}

template<typename T>
bool assign_check(const rclcpp::Parameter& parameter, const std::string& name, T& var)
{
    if(parameter.get_name() == name) {
        assign(parameter, var);
        return true;
    }
    return false;
}

rcl_interfaces::msg::ParameterDescriptor
descr(const std::string& description, const bool& read_only = false)
{
    rcl_interfaces::msg::ParameterDescriptor descr;

    descr.description = description;
    descr.read_only = read_only;

    return descr;
}

class AprilTagNode : public rclcpp::Node {
public:
    AprilTagNode(const rclcpp::NodeOptions& options);

    ~AprilTagNode() override;

private:
    struct FamilyHandle
    {
        apriltag_family_t* family;
        void (*destroy)(apriltag_family_t*);
    };

    const OnSetParametersCallbackHandle::SharedPtr cb_parameter;

    apriltag_detector_t* const td;
    std::vector<FamilyHandle> tag_families;

    // parameter
    std::mutex mutex;
    double tag_edge_size;
    std::atomic<int> max_hamming;
    std::atomic<double> min_decision_margin;
    std::atomic<bool> profile;
    TagRegistry tag_registry;

    const image_transport::CameraSubscriber sub_cam;
    const rclcpp::Publisher<apriltag_msgs::msg::AprilTagDetectionArray>::SharedPtr pub_detections;
    tf2_ros::TransformBroadcaster tf_broadcaster;

    pose_estimation_f estimate_pose = nullptr;

    void onCamera(const sensor_msgs::msg::Image::ConstSharedPtr& msg_img, const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg_ci);

    rcl_interfaces::msg::SetParametersResult onParameter(const std::vector<rclcpp::Parameter>& parameters);
};

RCLCPP_COMPONENTS_REGISTER_NODE(AprilTagNode)


AprilTagNode::AprilTagNode(const rclcpp::NodeOptions& options)
  : Node("apriltag", options),
    // parameter
    cb_parameter(add_on_set_parameters_callback(std::bind(&AprilTagNode::onParameter, this, std::placeholders::_1))),
    td(apriltag_detector_create()),
    // topics
    sub_cam(image_transport::create_camera_subscription(
        this,
        this->get_node_topics_interface()->resolve_topic_name("image_rect"),
        std::bind(&AprilTagNode::onCamera, this, std::placeholders::_1, std::placeholders::_2),
        declare_parameter("image_transport", "raw", descr({}, true)),
        rmw_qos_profile_sensor_data)),
    pub_detections(create_publisher<apriltag_msgs::msg::AprilTagDetectionArray>("detections", rclcpp::QoS(1))),
    tf_broadcaster(this)
{
    // read-only parameters
    // Keep the original single-family parameter for backwards compatibility.
    // When "families" is non-empty it takes precedence and all listed families
    // are registered in the same low-level detector.
    const std::string tag_family = declare_parameter("family", "36h11", descr("single tag family (legacy fallback)", true));
    auto family_names = declare_parameter("families", std::vector<std::string>{}, descr("tag families registered in one detector", true));
    auto family_bits_corrected = declare_parameter("family_bits_corrected", std::vector<int64_t>{}, descr("corrected bits used to build each family lookup table", true));
    auto family_max_codes = declare_parameter("family_max_codes", std::vector<int64_t>{}, descr("maximum codes loaded per family; 0 keeps the complete family", true));
    tag_edge_size = declare_parameter("size", 1.0, descr("default tag size", true));

    if(!std::isfinite(tag_edge_size) || !(tag_edge_size > 0.0)) {
        throw std::runtime_error("The default tag size must be positive and finite.");
    }

    if(family_names.empty()) {
        family_names.push_back(tag_family);
    }
    if(family_bits_corrected.empty()) {
        family_bits_corrected.assign(family_names.size(), 2);
    }
    if(family_max_codes.empty()) {
        family_max_codes.assign(family_names.size(), 0);
    }
    if(family_names.size() != family_bits_corrected.size() ||
       family_names.size() != family_max_codes.size()) {
        throw std::runtime_error(
            "Parameters 'families', 'family_bits_corrected' and 'family_max_codes' must have the same length.");
    }

    for(size_t i = 0; i < family_names.size(); i++) {
        if(!tag_fun.count(family_names[i])) {
            throw std::runtime_error("Unsupported tag family: " + family_names[i]);
        }
        if(family_bits_corrected[i] < 0 || family_bits_corrected[i] > 2) {
            throw std::runtime_error("family_bits_corrected values must be between 0 and 2.");
        }
        if(family_max_codes[i] < 0) {
            throw std::runtime_error("family_max_codes values must be non-negative.");
        }
    }

    // get tag names, IDs and sizes
    const auto ids = declare_parameter("tag.ids", std::vector<int64_t>{}, descr("tag ids", true));
    const auto frames = declare_parameter("tag.frames", std::vector<std::string>{}, descr("tag frame names per id; empty publishes every decoded tag under its generic name", true));
    const auto sizes = declare_parameter("tag.sizes", std::vector<double>{}, descr("tag sizes per id", true));
    const auto tag_id_families = declare_parameter("tag.families", std::vector<std::string>{}, descr("tag family per id; empty matches an id in every loaded family", true));

    // get method for estimating tag pose
    const std::string& pose_estimation_method =
        declare_parameter("pose_estimation_method", "pnp",
                          descr("pose estimation method: \"pnp\" (more accurate) or \"homography\" (faster), "
                                "set to \"\" (empty) to disable pose estimation",
                                true));

    if(!pose_estimation_method.empty()) {
        if(pose_estimation_methods.count(pose_estimation_method)) {
            estimate_pose = pose_estimation_methods.at(pose_estimation_method);
        }
        else {
            RCLCPP_ERROR_STREAM(get_logger(), "Unknown pose estimation method '" << pose_estimation_method << "'.");
        }
    }

    // detector parameters in "detector" namespace
    declare_parameter("detector.threads", td->nthreads, descr("number of threads"));
    declare_parameter("detector.decimate", td->quad_decimate, descr("decimate resolution for quad detection"));
    declare_parameter("detector.blur", td->quad_sigma, descr("sigma of Gaussian blur for quad detection"));
    declare_parameter("detector.refine", td->refine_edges, descr("snap to strong gradients"));
    declare_parameter("detector.sharpening", td->decode_sharpening, descr("sharpening of decoded images"));
    declare_parameter("detector.debug", td->debug, descr("write additional debugging images to working directory"));

    declare_parameter("max_hamming", 0, descr("reject detections with more corrected bits than allowed"));
    declare_parameter("min_decision_margin", 0.0, descr("reject detections with a lower decision margin; 0 keeps all"));
    declare_parameter("profile", false, descr("print profiling information to stdout"));

    tag_registry = TagRegistry(ids, frames, sizes, tag_id_families, family_names);
    if(tag_id_families.empty() && family_names.size() > 1 && !ids.empty()) {
        RCLCPP_WARN(get_logger(), "Several tag families are loaded without 'tag.families': equal ids of different families share one frame and size.");
    }

    std::map<std::string, uint32_t> decoded_codes;
    for(size_t i = 0; i < family_names.size(); i++) {
        const auto& functions = tag_fun.at(family_names[i]);
        apriltag_family_t* family = functions.first();
        const uint32_t available_codes = family->ncodes;

        if(family_max_codes[i] > 0) {
            family->ncodes = std::min<uint32_t>(
                available_codes,
                static_cast<uint32_t>(family_max_codes[i]));
        }

        apriltag_detector_add_family_bits(
            td, family, static_cast<int>(family_bits_corrected[i]));
        tag_families.push_back({family, functions.second});

        RCLCPP_INFO(
            get_logger(), "Loaded tag family %s (%u/%u codes, %ld corrected bits).",
            family->name, family->ncodes, available_codes,
            static_cast<long>(family_bits_corrected[i]));
        decoded_codes[family_names[i]] = family->ncodes;
    }
    tag_registry.check_codes(decoded_codes);
}

AprilTagNode::~AprilTagNode()
{
    apriltag_detector_destroy(td);
    for(auto& handle : tag_families) {
        handle.destroy(handle.family);
    }
}

void AprilTagNode::onCamera(const sensor_msgs::msg::Image::ConstSharedPtr& msg_img,
                            const sensor_msgs::msg::CameraInfo::ConstSharedPtr& msg_ci)
{
    // camera intrinsics for rectified images
    const std::array<double, 4> intrinsics = {msg_ci->p[0], msg_ci->p[5], msg_ci->p[2], msg_ci->p[6]};

    // check for valid intrinsics
    const bool calibrated = msg_ci->width && msg_ci->height &&
                            intrinsics[0] && intrinsics[1] && intrinsics[2] && intrinsics[3];

    if(estimate_pose != nullptr && !calibrated) {
        RCLCPP_WARN_STREAM(get_logger(), "The camera is not calibrated! Set 'pose_estimation_method' to \"\" (empty) to disable pose estimation and this warning.");
    }

    // convert to 8bit monochrome image
    const cv::Mat img_uint8 = cv_bridge::toCvShare(msg_img, "mono8")->image;

    image_u8_t im{img_uint8.cols, img_uint8.rows, img_uint8.cols, img_uint8.data};

    // detect tags
    mutex.lock();
    zarray_t* detections = apriltag_detector_detect(td, &im);
    mutex.unlock();

    if(profile)
        timeprofile_display(td->tp);

    apriltag_msgs::msg::AprilTagDetectionArray msg_detections;
    msg_detections.header = msg_img->header;

    std::vector<geometry_msgs::msg::TransformStamped> tfs;

    for(int i = 0; i < zarray_size(detections); i++) {
        apriltag_detection_t* det;
        zarray_get(detections, i, &det);

        RCLCPP_DEBUG(get_logger(),
                     "detection %3d: id (%2dx%2d)-%-4d, hamming %d, margin %8.3f\n",
                     i, det->family->nbits, det->family->h, det->id,
                     det->hamming, det->decision_margin);

        const std::string family(det->family->name);

        // ignore untracked tags
        if(!tag_registry.tracked(family, det->id)) { continue; }

        // reject detections with more corrected bits than allowed or with a low decision margin
        if(!accept_detection(det->hamming, det->decision_margin, max_hamming, min_decision_margin)) { continue; }

        // detection
        apriltag_msgs::msg::AprilTagDetection msg_detection;
        msg_detection.family = family;
        msg_detection.id = det->id;
        msg_detection.hamming = det->hamming;
        msg_detection.decision_margin = det->decision_margin;
        msg_detection.centre.x = det->c[0];
        msg_detection.centre.y = det->c[1];
        std::memcpy(msg_detection.corners.data(), det->p, sizeof(double) * 8);
        std::memcpy(msg_detection.homography.data(), det->H->data, sizeof(double) * 9);
        msg_detections.detections.push_back(msg_detection);

        // 3D orientation and position
        if(estimate_pose != nullptr && calibrated) {
            geometry_msgs::msg::TransformStamped tf;
            tf.header = msg_img->header;
            // set child frame name by generic tag name or configured tag name
            tf.child_frame_id = tag_registry.frame(family, det->id);
            const double size = tag_registry.size(family, det->id, tag_edge_size);
            tf.transform = estimate_pose(det, intrinsics, size);
            tfs.push_back(tf);
        }
    }

    pub_detections->publish(msg_detections);

    if(estimate_pose != nullptr)
        tf_broadcaster.sendTransform(tfs);

    apriltag_detections_destroy(detections);
}

rcl_interfaces::msg::SetParametersResult
AprilTagNode::onParameter(const std::vector<rclcpp::Parameter>& parameters)
{
    rcl_interfaces::msg::SetParametersResult result;

    // Also reached by the declaration, so a bad start value stops the node.
    for(const rclcpp::Parameter& parameter : parameters) {
        if(parameter.get_name() == "min_decision_margin" && parameter.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE &&
           !std::isfinite(parameter.as_double())) {
            result.successful = false;
            result.reason = "min_decision_margin must be finite";
            return result;
        }
    }

    mutex.lock();

    for(const rclcpp::Parameter& parameter : parameters) {
        RCLCPP_DEBUG_STREAM(get_logger(), "setting: " << parameter);

        IF("detector.threads", td->nthreads)
        IF("detector.decimate", td->quad_decimate)
        IF("detector.blur", td->quad_sigma)
        IF("detector.refine", td->refine_edges)
        IF("detector.sharpening", td->decode_sharpening)
        IF("detector.debug", td->debug)
        IF("max_hamming", max_hamming)
        IF("min_decision_margin", min_decision_margin)
        IF("profile", profile)
    }

    mutex.unlock();

    result.successful = true;

    return result;
}
