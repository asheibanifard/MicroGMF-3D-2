#!/usr/bin/env bash
# MLOps environment setup — configures AWS S3 and GitHub for the pipeline.
# Usage: bash scripts/setup_env.sh

set -euo pipefail

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

info()    { echo -e "${CYAN}[INFO]${NC}  $*"; }
success() { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()    { echo -e "${YELLOW}[WARN]${NC}  $*"; }
error()   { echo -e "${RED}[ERROR]${NC} $*" >&2; exit 1; }

prompt() {
    # prompt <var_name> <display_label> [secret]
    local var="$1" label="$2" secret="${3:-}"
    if [[ -n "${!var:-}" ]]; then
        info "$label already set via environment — skipping prompt."
        return
    fi
    if [[ "$secret" == "secret" ]]; then
        read -rsp "  Enter $label: " "$var"
        echo
    else
        read -rp  "  Enter $label: " "$var"
    fi
    export "$var"
}

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Prerequisite checks
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "════════════════════════════════════════════════"
echo "  MLOps Environment Setup"
echo "════════════════════════════════════════════════"
echo

info "Checking prerequisites..."

command -v aws  &>/dev/null || error "AWS CLI not found. Install it: https://docs.aws.amazon.com/cli/latest/userguide/install-cliv2.html"
command -v git  &>/dev/null || error "Git not found. Install it: https://git-scm.com/downloads"
command -v ssh  &>/dev/null || error "SSH not found. Install openssh-client."
command -v pip  &>/dev/null || error "pip not found. Install Python 3.12+ first."

success "All prerequisites found."

# ─────────────────────────────────────────────────────────────────────────────
# Step 0: Python dependencies (CUDA vs CPU auto-detection)
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "────────────────────────────────────────────────"
echo "  Python Dependencies"
echo "────────────────────────────────────────────────"

# Detect whether an NVIDIA GPU + driver is available
if command -v nvidia-smi &>/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader &>/dev/null; then
    CUDA_VERSION=$(nvidia-smi | grep -oP "CUDA Version: \K[0-9]+\.[0-9]+" || echo "unknown")
    info "NVIDIA GPU detected (driver CUDA ${CUDA_VERSION}). Installing CUDA build..."

    # Choose the right wheel index based on driver version
    if [[ "$CUDA_VERSION" == 11.* ]]; then
        info "Driver supports CUDA 11.x → installing cu118 wheels"
        pip install \
            torch==2.6.0+cu118 torchvision==0.21.0+cu118 torchaudio==2.6.0+cu118 \
            --index-url https://download.pytorch.org/whl/cu118 --quiet
    else
        info "Driver supports CUDA 12.x → installing cu124 wheels (default)"
        pip install \
            torch==2.6.0+cu124 torchvision==0.21.0+cu124 torchaudio==2.6.0+cu124 \
            --index-url https://download.pytorch.org/whl/cu124 --quiet
    fi

    # Install remaining deps from requirements.txt (skip torch lines already installed)
    pip install \
        lightning==2.6.1 pytorch-lightning==2.6.1 torchmetrics==1.9.0 \
        "dvc[s3]==3.67.1" great-expectations==1.16.1 pandera==0.23.1 \
        numpy==2.4.4 pandas==2.3.3 scikit-learn==1.8.0 pyarrow==20.0.0 \
        mlflow==3.11.1 bentoml==1.4.38 evidently==0.7.21 \
        pydantic==2.13.2 pydantic-settings==2.13.1 PyYAML==6.0.3 python-dotenv==1.1.1 \
        --quiet

    success "CUDA dependencies installed."
    info "Verifying GPU visibility..."
    python3 scripts/check_cuda.py || warn "GPU check failed — training will fall back to CPU."
else
    warn "No NVIDIA GPU detected. Installing CPU-only build..."
    pip install -r requirements-cpu.txt --quiet
    success "CPU dependencies installed."
fi

# ─────────────────────────────────────────────────────────────────────────────
# Step 2: AWS S3 configuration
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "────────────────────────────────────────────────"
echo "  AWS S3 Configuration"
echo "────────────────────────────────────────────────"

prompt AWS_ACCESS_KEY_ID     "AWS Access Key ID"     secret
prompt AWS_SECRET_ACCESS_KEY "AWS Secret Access Key" secret
prompt AWS_DEFAULT_REGION    "AWS Default Region (e.g. eu-west-2)"
prompt S3_BUCKET_NAME        "S3 Bucket Name (e.g. my-mlops-bucket)"

info "Writing AWS credentials..."
mkdir -p "$HOME/.aws"

# Credentials file
cat > "$HOME/.aws/credentials" <<EOF
[default]
aws_access_key_id     = ${AWS_ACCESS_KEY_ID}
aws_secret_access_key = ${AWS_SECRET_ACCESS_KEY}
EOF
chmod 600 "$HOME/.aws/credentials"

# Config file
cat > "$HOME/.aws/config" <<EOF
[default]
region = ${AWS_DEFAULT_REGION}
output = json
EOF
chmod 600 "$HOME/.aws/config"

success "AWS credentials written to ~/.aws/"

# Verify connectivity
info "Verifying AWS credentials..."
if aws sts get-caller-identity --output table 2>/dev/null; then
    success "AWS authentication successful."
else
    error "AWS authentication failed. Check your Access Key ID and Secret."
fi

# Check / create S3 bucket
info "Checking S3 bucket: s3://${S3_BUCKET_NAME}..."
if aws s3 ls "s3://${S3_BUCKET_NAME}" &>/dev/null; then
    success "Bucket already exists: s3://${S3_BUCKET_NAME}"
else
    warn "Bucket not found. Creating s3://${S3_BUCKET_NAME} in ${AWS_DEFAULT_REGION}..."
    if [[ "$AWS_DEFAULT_REGION" == "us-east-1" ]]; then
        aws s3api create-bucket \
            --bucket "${S3_BUCKET_NAME}" \
            --region "${AWS_DEFAULT_REGION}"
    else
        aws s3api create-bucket \
            --bucket "${S3_BUCKET_NAME}" \
            --region "${AWS_DEFAULT_REGION}" \
            --create-bucket-configuration LocationConstraint="${AWS_DEFAULT_REGION}"
    fi

    # Block all public access
    aws s3api put-public-access-block \
        --bucket "${S3_BUCKET_NAME}" \
        --public-access-block-configuration \
            "BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true"

    # Enable versioning (important for DVC artifact reproducibility)
    aws s3api put-bucket-versioning \
        --bucket "${S3_BUCKET_NAME}" \
        --versioning-configuration Status=Enabled

    success "Bucket created and hardened: s3://${S3_BUCKET_NAME}"
fi

# Write bucket name to project config so pipeline steps can read it
ENV_FILE=".env"
if [[ -f "$ENV_FILE" ]]; then
    # Update existing entry if present, otherwise append
    if grep -q "^S3_BUCKET_NAME=" "$ENV_FILE"; then
        sed -i "s|^S3_BUCKET_NAME=.*|S3_BUCKET_NAME=${S3_BUCKET_NAME}|" "$ENV_FILE"
    else
        echo "S3_BUCKET_NAME=${S3_BUCKET_NAME}" >> "$ENV_FILE"
    fi
else
    echo "S3_BUCKET_NAME=${S3_BUCKET_NAME}" > "$ENV_FILE"
fi
if grep -q "^AWS_DEFAULT_REGION=" "$ENV_FILE"; then
    sed -i "s|^AWS_DEFAULT_REGION=.*|AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION}|" "$ENV_FILE"
else
    echo "AWS_DEFAULT_REGION=${AWS_DEFAULT_REGION}" >> "$ENV_FILE"
fi
success ".env updated with bucket config."

# ─────────────────────────────────────────────────────────────────────────────
# Step 3: GitHub configuration
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "────────────────────────────────────────────────"
echo "  GitHub Configuration"
echo "────────────────────────────────────────────────"

prompt GIT_USER_NAME  "Git user name (e.g. Jane Doe)"
prompt GIT_USER_EMAIL "Git user email"
prompt GITHUB_REPO    "GitHub repo (e.g. org/repo-name)"

info "Setting global Git identity..."
git config --global user.name  "$GIT_USER_NAME"
git config --global user.email "$GIT_USER_EMAIL"
git config --global init.defaultBranch main
git config --global pull.rebase false
success "Git identity configured."

# SSH key setup for GitHub
SSH_KEY="$HOME/.ssh/id_ed25519_github"

if [[ -f "$SSH_KEY" ]]; then
    warn "SSH key already exists at ${SSH_KEY} — skipping generation."
else
    info "Generating ED25519 SSH key for GitHub..."
    ssh-keygen -t ed25519 -C "$GIT_USER_EMAIL" -f "$SSH_KEY" -N ""
    success "SSH key generated: ${SSH_KEY}"
fi

# Add key to ssh-agent
info "Adding key to ssh-agent..."
eval "$(ssh-agent -s)" &>/dev/null
ssh-add "$SSH_KEY" 2>/dev/null
success "Key added to ssh-agent."

# Configure SSH to use this key for GitHub
SSH_CONFIG="$HOME/.ssh/config"
if ! grep -q "Host github.com" "$SSH_CONFIG" 2>/dev/null; then
    mkdir -p "$HOME/.ssh"
    cat >> "$SSH_CONFIG" <<EOF

Host github.com
    HostName github.com
    User git
    IdentityFile ${SSH_KEY}
    AddKeysToAgent yes
EOF
    chmod 600 "$SSH_CONFIG"
    success "SSH config updated for github.com."
else
    warn "github.com entry already in ~/.ssh/config — skipping."
fi

# Print public key for the user to add to GitHub
echo
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo -e "${YELLOW}  ACTION REQUIRED: Add this public key to GitHub${NC}"
echo -e "${YELLOW}  → https://github.com/settings/ssh/new${NC}"
echo -e "${YELLOW}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
echo
cat "${SSH_KEY}.pub"
echo
read -rp "  Press ENTER once you have added the key to GitHub..."

# Verify GitHub SSH connection
info "Testing GitHub SSH connection..."
if ssh -T git@github.com -o StrictHostKeyChecking=no 2>&1 | grep -q "successfully authenticated"; then
    success "GitHub SSH authentication successful."
else
    warn "Could not verify GitHub SSH. Ensure the public key is added to your GitHub account."
fi

# Set remote origin if inside a git repo
if git rev-parse --git-dir &>/dev/null; then
    if git remote get-url origin &>/dev/null; then
        warn "Remote 'origin' already set: $(git remote get-url origin)"
    else
        info "Setting remote origin to git@github.com:${GITHUB_REPO}.git..."
        git remote add origin "git@github.com:${GITHUB_REPO}.git"
        success "Remote origin set."
    fi
else
    warn "Not inside a Git repository — skipping remote origin setup."
fi

# ─────────────────────────────────────────────────────────────────────────────
# Step 4: DVC remote (links S3 bucket to DVC)
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "────────────────────────────────────────────────"
echo "  DVC Remote Configuration (S3)"
echo "────────────────────────────────────────────────"

if command -v dvc &>/dev/null; then
    if git rev-parse --git-dir &>/dev/null; then
        if ! dvc remote list 2>/dev/null | grep -q "s3remote"; then
            info "Configuring DVC remote pointing to s3://${S3_BUCKET_NAME}/dvc-store..."
            dvc remote add -d s3remote "s3://${S3_BUCKET_NAME}/dvc-store"
            dvc remote modify s3remote region "${AWS_DEFAULT_REGION}"
            success "DVC remote 's3remote' configured."
        else
            warn "DVC remote 's3remote' already exists — skipping."
        fi
    else
        warn "Not inside a Git repo — skipping DVC remote setup."
    fi
else
    warn "DVC not installed — skipping DVC remote setup. Install with: pip install dvc[s3]"
fi

# ─────────────────────────────────────────────────────────────────────────────
# Done
# ─────────────────────────────────────────────────────────────────────────────

echo
echo "════════════════════════════════════════════════"
echo -e "${GREEN}  Setup complete!${NC}"
echo "════════════════════════════════════════════════"
echo
echo "  AWS profile : ~/.aws/credentials (default)"
echo "  S3 bucket   : s3://${S3_BUCKET_NAME}"
echo "  Git identity: ${GIT_USER_NAME} <${GIT_USER_EMAIL}>"
echo "  SSH key     : ${SSH_KEY}"
echo "  GitHub repo : ${GITHUB_REPO}"
echo
echo "  Next steps:"
echo "    1. Source environment vars : source .env"
echo "    2. Push data to S3 with DVC: dvc push"
echo "    3. Push code to GitHub     : git push -u origin main"
echo
