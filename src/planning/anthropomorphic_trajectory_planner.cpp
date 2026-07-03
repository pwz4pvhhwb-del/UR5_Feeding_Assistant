#include <ros/ros.h>
#include <moveit/move_group_interface/move_group_interface.h>
#include <geometry_msgs/PoseStamped.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.h>
#include <vector>
#include <cmath>
#include <std_msgs/Bool.h>

class AnthropomorphicPlanner {
private:
    ros::NodeHandle nh_;
    ros::Subscriber target_pose_sub_;
    moveit::planning_interface::MoveGroupInterface move_group_;
    // 在类成员变量中增加 publisher
    ros::Publisher trigger_pub_ = nh_.advertise<std_msgs::Bool>("/feeding/approach_completed", 1);
    
    double arc_radius_ = 0.2;         // 论文 4.2 节：0.45m 仿生前臂半径（IK奇异点原因，改成0.2m
    double linear_entry_dist_ = 0.018; // 论文 4.2 节：18mm 刚性直线入嘴深度
    
    bool action_locked_ = false;       // 系统安全锁：防止高频视觉数据导致 MoveIt 崩溃

public:
    AnthropomorphicPlanner() : move_group_("manipulator") {
        // 第一性原理：安全限速是物理交互的底线
        move_group_.setMaxVelocityScalingFactor(0.05); 
        move_group_.setMaxAccelerationScalingFactor(0.05);

        // 订阅 4.1 节节点输出的融合目标位姿
        target_pose_sub_ = nh_.subscribe("/target_feeding_pose", 1, &AnthropomorphicPlanner::poseCallback, this);
        ROS_INFO("[Section 4.2] Anthropomorphic Planner Ready. Waiting for vision trigger...");
    }

    void poseCallback(const geometry_msgs::PoseStamped::ConstPtr& msg) {
        if (action_locked_) return; // 喂食动作执行中，无视新的视觉输入
        
        ROS_INFO("====================================================");
        ROS_INFO("[Event Triggered] Valid target received! Locking pipeline.");
        action_locked_ = true; // 上锁

        geometry_msgs::Pose mouth_target = msg->pose;
        executeFeedingMotion(mouth_target);

        ROS_WARN("Motion completed. Node is locked for safety. (To be handled by Sec 5.0 Force Control)");
    }

    void executeFeedingMotion(geometry_msgs::Pose mouth_target) {
        std::vector<geometry_msgs::Pose> waypoints;

        // --- 步骤 1：运动学姿态降维，计算悬停点 (Hover Point) ---
        tf2::Quaternion q;
        tf2::fromMsg(mouth_target.orientation, q);
        tf2::Vector3 local_z_axis(0, 0, 1);
        tf2::Vector3 global_z_axis = tf2::quatRotate(q, local_z_axis);

        geometry_msgs::Pose hover_pose = mouth_target;
        hover_pose.position.x -= linear_entry_dist_ * global_z_axis.x();
        hover_pose.position.y -= linear_entry_dist_ * global_z_axis.y();
        hover_pose.position.z -= linear_entry_dist_ * global_z_axis.z();

        // --- 步骤 2：生成 0.2m 向上圆弧逼近航点 (Arc Approach) ---
        geometry_msgs::Point arc_center;
        arc_center.x = hover_pose.position.x;
        arc_center.y = hover_pose.position.y;
        arc_center.z = hover_pose.position.z - arc_radius_; 

        int arc_steps = 20; 
        double start_angle = -M_PI / 6; // -30度
        double end_angle = 0.0;         

        for (int i = 0; i <= arc_steps; ++i) {
            double theta = start_angle + (end_angle - start_angle) * (double)i / arc_steps;
            geometry_msgs::Pose pt = hover_pose;
            pt.position.x = arc_center.x + arc_radius_ * sin(theta);
            pt.position.z = arc_center.z + arc_radius_ * cos(theta);
            pt.orientation = hover_pose.orientation; // 强约束姿态，消除 Jarring motion
            waypoints.push_back(pt);
        }

        /*
        ======
        anthropomorphic_trajectory_planner.cpp 中死板的位置控制会直接导致力控无法介入。我们需要将最后 18mm 的入嘴动作（Entry Phase）交给 bite_transfer_controller.cpp 的导纳控制来完成,所以步骤3不要了。
        ======
        // --- 步骤 3：生成 18mm 一维线性入袭航点 (1D Linear Insertion) ---
        int linear_steps = 5;
        for (int i = 1; i <= linear_steps; ++i) {
            geometry_msgs::Pose pt = waypoints.back();
            pt.position.x += (linear_entry_dist_ / linear_steps) * global_z_axis.x();
            pt.position.y += (linear_entry_dist_ / linear_steps) * global_z_axis.y();
            pt.position.z += (linear_entry_dist_ / linear_steps) * global_z_axis.z();
            waypoints.push_back(pt);
        }
        */

        // --- 步骤 4：调用 MoveIt 笛卡尔插补并执行 ---
        moveit_msgs::RobotTrajectory trajectory;
        ROS_INFO("Computing Cartesian path to Hover Point...");
        
        // 执行笛卡尔路径计算
        double fraction = move_group_.computeCartesianPath(waypoints, 0.01, trajectory);
        
        // 打印真实的求解成功率，方便你在终端里排查奇异点问题
        ROS_INFO("Path planning fraction: %.2f%%", fraction * 100.0);
        
        // 只有当成功率大于 95% 时，才真正让 UR5 动起来
        if (fraction > 0.95) {
            ROS_INFO("Executing approach trajectory. Arm is moving...");
            move_group_.execute(trajectory);
            
            // 动作安全执行完毕，发布控制权交接信号 (交接棒给导纳控制器)
            std_msgs::Bool trigger_msg;
            trigger_msg.data = true;
            trigger_pub_.publish(trigger_msg);
            ROS_INFO("Hover point reached successfully! Handing over control to Admittance Controller.");
        } else {
            // 如果 fraction 只有 50%，这里会拦截执行，并提示你修改基座位置或目标姿态
            ROS_ERROR("Path planning failed (IK Singularity or Collision). Only computed %.2f%%. Action aborted.", fraction * 100.0);
        }
        
        
    }
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "anthropomorphic_trajectory_planner");
    ros::AsyncSpinner spinner(2);
    spinner.start();
    AnthropomorphicPlanner planner;
    ros::waitForShutdown();
    return 0;
}
