#!/bin/bash
# USK x Isaac — cloud bring-up, part 1 of 2 (runs on YOUR MAC).
# Launches an AWS GPU instance ready for Isaac Lab, then prints the
# ssh + scp commands to continue with instance_setup.sh.
#
# HONESTY HEADER: authored on a Mac that cannot run Isaac; the aws-cli
# flow below is standard but UNTESTED-BY-AUTHOR end to end. Costs are
# real money: g6.xlarge ~ $0.80-1.00/hr on-demand (check your region).
# Stop/terminate the instance when done.
#
# Prereqs on the Mac:
#   brew install awscli && aws configure     # needs an AWS account
#   An EC2 key pair (or let this script create one).
#   A GPU quota for G instances in your region (request via AWS console
#   "Service Quotas -> EC2 -> Running On-Demand G and VT instances" if 0).
set -euo pipefail

REGION="${USK_AWS_REGION:-eu-central-1}"        # Frankfurt; change freely
ITYPE="${USK_INSTANCE_TYPE:-g6.xlarge}"         # L4 24GB; g5.xlarge (A10G) also fine
KEYNAME="${USK_KEY_NAME:-usk-isaac}"
SG_NAME="usk-isaac-ssh"

echo "== region $REGION, instance $ITYPE =="

# key pair (created once, saved locally)
if ! aws ec2 describe-key-pairs --region "$REGION" \
      --key-names "$KEYNAME" >/dev/null 2>&1; then
  aws ec2 create-key-pair --region "$REGION" --key-name "$KEYNAME" \
    --query 'KeyMaterial' --output text > ~/.ssh/${KEYNAME}.pem
  chmod 600 ~/.ssh/${KEYNAME}.pem
  echo "created key ~/.ssh/${KEYNAME}.pem"
fi

# security group allowing ssh from your current IP only
MYIP=$(curl -s https://checkip.amazonaws.com)/32
SGID=$(aws ec2 describe-security-groups --region "$REGION" \
  --filters Name=group-name,Values=$SG_NAME \
  --query 'SecurityGroups[0].GroupId' --output text 2>/dev/null || true)
if [ "$SGID" = "None" ] || [ -z "$SGID" ]; then
  SGID=$(aws ec2 create-security-group --region "$REGION" \
    --group-name $SG_NAME --description "USK Isaac ssh" \
    --query 'GroupId' --output text)
  aws ec2 authorize-security-group-ingress --region "$REGION" \
    --group-id "$SGID" --protocol tcp --port 22 --cidr "$MYIP"
fi

# Deep Learning Base GPU AMI (Ubuntu 22.04) — NVIDIA driver preinstalled
AMI=$(aws ec2 describe-images --region "$REGION" --owners amazon \
  --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*" \
  --query 'sort_by(Images,&CreationDate)[-1].ImageId' --output text)
echo "AMI: $AMI"

IID=$(aws ec2 run-instances --region "$REGION" \
  --image-id "$AMI" --instance-type "$ITYPE" \
  --key-name "$KEYNAME" --security-group-ids "$SGID" \
  --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=200,VolumeType=gp3}' \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=usk-isaac}]' \
  --query 'Instances[0].InstanceId' --output text)
echo "instance: $IID (waiting for running...)"
aws ec2 wait instance-running --region "$REGION" --instance-ids "$IID"
IP=$(aws ec2 describe-instances --region "$REGION" --instance-ids "$IID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)

cat <<NEXT

== INSTANCE UP: $IP ==
Next (give it ~1 min to boot ssh):

  # 1) copy the bridge + the policy weights + the setup script
  scp -i ~/.ssh/${KEYNAME}.pem \\
      isaac/usk_isaac_bridge.py isaac/instance_setup.sh \\
      ../external/unitree_rl_gym/deploy/pre_train/g1/motion.pt \\
      ubuntu@${IP}:~

  # 2) run the one-time setup (Isaac Sim + Isaac Lab, ~20-30 min)
  ssh -i ~/.ssh/${KEYNAME}.pem ubuntu@${IP} 'bash instance_setup.sh'

  # 3) run the USK bridge gates
  ssh -i ~/.ssh/${KEYNAME}.pem ubuntu@${IP} \\
      '~/IsaacLab/isaaclab.sh -p ~/usk_isaac_bridge.py --headless'

  # 4) WHEN DONE — this meter is running:
  aws ec2 terminate-instances --region $REGION --instance-ids $IID
NEXT
