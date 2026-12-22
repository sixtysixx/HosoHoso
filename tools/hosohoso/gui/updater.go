package main

import (
	"archive/zip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"
)

var (
	CurrentVersion = "v0.3.0"
	RepoOwner      = "sixtysixx"
	RepoName       = "hosohoso"
	apiBaseURL     = "https://api.github.com"
	httpClient     = &http.Client{Timeout: 15 * time.Second}
	// updateDownloadPrefix restricts updates to the repository's own GitHub releases.
	updateDownloadPrefix = fmt.Sprintf("https://github.com/%s/%s/releases/", RepoOwner, RepoName)
)

type UpdateInfo struct {
	Available      bool   `json:"available"`
	CurrentVersion string `json:"currentVersion"`
	LatestVersion  string `json:"latestVersion"`
	ReleaseNotes   string `json:"releaseNotes"`
	DownloadURL    string `json:"downloadURL"`
	PublishedAt    string `json:"publishedAt"`
}

type githubAsset struct {
	Name               string `json:"name"`
	BrowserDownloadURL string `json:"browser_download_url"`
}

type githubRelease struct {
	TagName     string        `json:"tag_name"`
	Name        string        `json:"name"`
	Body        string        `json:"body"`
	PublishedAt string        `json:"published_at"`
	Assets      []githubAsset `json:"assets"`
}

// parseSemver decomposes a tag like "v0.3.1" into [0, 3, 1] and prerelease string.
func parseSemver(v string) ([]int, string) {
	v = strings.TrimSpace(v)
	v = strings.TrimPrefix(v, "hosohoso-")
	v = strings.TrimPrefix(v, "v")
	v = strings.TrimPrefix(v, "V")

	parts := strings.SplitN(v, "-", 2)
	pre := ""
	if len(parts) > 1 {
		pre = parts[1]
	}

	numStrs := strings.Split(parts[0], ".")
	nums := make([]int, len(numStrs))
	for i, s := range numStrs {
		n, _ := strconv.Atoi(s)
		nums[i] = n
	}
	return nums, pre
}

// isNewerVersion returns true if latest is strictly newer than current.
func isNewerVersion(latest, current string) bool {
	lNums, lPre := parseSemver(latest)
	cNums, cPre := parseSemver(current)

	maxLen := len(lNums)
	if len(cNums) > maxLen {
		maxLen = len(cNums)
	}

	for i := 0; i < maxLen; i++ {
		lVal := 0
		if i < len(lNums) {
			lVal = lNums[i]
		}
		cVal := 0
		if i < len(cNums) {
			cVal = cNums[i]
		}
		if lVal > cVal {
			return true
		}
		if lVal < cVal {
			return false
		}
	}

	// If numeric parts are equal:
	// A non-prerelease is newer than a prerelease (e.g. 1.0.0 > 1.0.0-rc1)
	if lPre == "" && cPre != "" {
		return true
	}
	if lPre != "" && cPre == "" {
		return false
	}
	if lPre != "" && cPre != "" {
		return lPre > cPre
	}

	return false
}

// CheckForUpdate checks GitHub for the latest release and returns update details.
func CheckForUpdate() (*UpdateInfo, error) {
	url := fmt.Sprintf("%s/repos/%s/%s/releases/latest", apiBaseURL, RepoOwner, RepoName)
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, url, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create update request: %w", err)
	}

	req.Header.Set("User-Agent", "hosohoso-updater/"+CurrentVersion)
	req.Header.Set("Accept", "application/vnd.github.v3+json")

	resp, err := httpClient.Do(req)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch release info: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("GitHub API returned status %d", resp.StatusCode)
	}

	var rel githubRelease
	if err := json.NewDecoder(resp.Body).Decode(&rel); err != nil {
		return nil, fmt.Errorf("failed to parse release info: %w", err)
	}

	downloadURL := ""
	// Search for windows zip archive first, then direct .exe asset
	for _, a := range rel.Assets {
		if strings.EqualFold(a.Name, "hosohoso-windows-amd64.zip") {
			downloadURL = a.BrowserDownloadURL
			break
		}
	}
	if downloadURL == "" {
		for _, a := range rel.Assets {
			if strings.HasSuffix(strings.ToLower(a.Name), ".zip") && strings.Contains(strings.ToLower(a.Name), "windows") {
				downloadURL = a.BrowserDownloadURL
				break
			}
		}
	}
	if downloadURL == "" {
		for _, a := range rel.Assets {
			if strings.EqualFold(a.Name, "hosohoso.exe") {
				downloadURL = a.BrowserDownloadURL
				break
			}
		}
	}

	newer := isNewerVersion(rel.TagName, CurrentVersion)

	info := &UpdateInfo{
		Available:      newer && downloadURL != "",
		CurrentVersion: CurrentVersion,
		LatestVersion:  rel.TagName,
		ReleaseNotes:   rel.Body,
		DownloadURL:    downloadURL,
		PublishedAt:    rel.PublishedAt,
	}

	return info, nil
}

// extractZipEntry extracts a single target file from a zip archive into dstPath.
func extractZipEntry(zipPath, targetFileName, dstPath string) error {
	r, err := zip.OpenReader(zipPath)
	if err != nil {
		return fmt.Errorf("failed to open zip file: %w", err)
	}
	defer r.Close()

	for _, f := range r.File {
		if f.FileInfo().IsDir() {
			continue
		}
		if strings.EqualFold(filepath.Base(f.Name), targetFileName) {
			rc, err := f.Open()
			if err != nil {
				return fmt.Errorf("failed to open file inside zip: %w", err)
			}
			defer rc.Close()

			out, err := os.OpenFile(dstPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o755)
			if err != nil {
				return fmt.Errorf("failed to create destination file: %w", err)
			}
			defer out.Close()

			if _, err := io.Copy(out, rc); err != nil {
				return fmt.Errorf("failed to write extracted file: %w", err)
			}
			return nil
		}
	}
	return fmt.Errorf("file %s not found in zip archive", targetFileName)
}

// validateUpdateURL rejects download URLs outside the repository's GitHub releases.
func validateUpdateURL(downloadURL string) error {
	if !strings.HasPrefix(downloadURL, updateDownloadPrefix) {
		return fmt.Errorf("refusing update from untrusted URL %q: it must start with %s", downloadURL, updateDownloadPrefix)
	}
	return nil
}

// fetchExpectedSHA256 reads SHA256SUMS.txt and returns the digest for assetName.
func fetchExpectedSHA256(sumsURL, assetName string) (string, error) {
	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, sumsURL, nil)
	if err != nil {
		return "", fmt.Errorf("failed to create checksum request: %w", err)
	}
	req.Header.Set("User-Agent", "hosohoso-updater/"+CurrentVersion)
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("failed to download checksums: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("checksum server returned status %d", resp.StatusCode)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return "", fmt.Errorf("failed to read checksum file: %w", err)
	}
	for _, line := range strings.Split(string(body), "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		name := strings.TrimPrefix(fields[1], "*")
		if name != assetName {
			continue
		}
		sum := strings.ToLower(fields[0])
		if len(sum) != sha256.Size*2 {
			return "", fmt.Errorf("malformed checksum for %s in %s", assetName, sumsURL)
		}
		return sum, nil
	}
	return "", fmt.Errorf("no checksum entry for %s in %s", assetName, sumsURL)
}

// fileSHA256 returns the lowercase hex SHA-256 digest of the file at filePath.
func fileSHA256(filePath string) (string, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return "", fmt.Errorf("failed to open file for checksum: %w", err)
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", fmt.Errorf("failed to hash file: %w", err)
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// DownloadAndInstallUpdate downloads the release asset, verifies its SHA-256
// against the release's SHA256SUMS.txt, extracts it if zip, stages the binary,
// prepares the replacement command / script, and returns a status string.
func DownloadAndInstallUpdate(downloadURL string) (string, error) {
	if downloadURL == "" {
		return "", fmt.Errorf("download URL cannot be empty")
	}
	if err := validateUpdateURL(downloadURL); err != nil {
		return "", err
	}

	tempDir, err := os.MkdirTemp("", "hosohoso-update-*")
	if err != nil {
		return "", fmt.Errorf("failed to create temp dir: %w", err)
	}
	succeeded := false
	defer func() {
		if !succeeded {
			os.RemoveAll(tempDir)
		}
	}()

	req, err := http.NewRequestWithContext(context.Background(), http.MethodGet, downloadURL, nil)
	if err != nil {
		return "", fmt.Errorf("failed to create download request: %w", err)
	}
	req.Header.Set("User-Agent", "hosohoso-updater/"+CurrentVersion)

	resp, err := httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("failed to download update: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("download server returned status %d", resp.StatusCode)
	}

	cleanURL := downloadURL
	if i := strings.IndexAny(cleanURL, "?#"); i >= 0 {
		cleanURL = cleanURL[:i]
	}
	assetName := path.Base(cleanURL)
	sumsURL := cleanURL[:strings.LastIndex(cleanURL, "/")+1] + "SHA256SUMS.txt"

	isZip := strings.HasSuffix(strings.ToLower(downloadURL), ".zip")
	var downloadedPath string

	if isZip {
		downloadedPath = filepath.Join(tempDir, "update.zip")
	} else {
		downloadedPath = filepath.Join(tempDir, "hosohoso.exe")
	}
	f, err := os.OpenFile(downloadedPath, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o644)
	if err != nil {
		return "", fmt.Errorf("failed to create temp download file: %w", err)
	}
	if _, err := io.Copy(f, resp.Body); err != nil {
		f.Close()
		return "", fmt.Errorf("failed to save update file: %w", err)
	}
	if err := f.Close(); err != nil {
		return "", fmt.Errorf("failed to close temp download file: %w", err)
	}

	expectedSum, err := fetchExpectedSHA256(sumsURL, assetName)
	if err != nil {
		return "", fmt.Errorf("failed to verify update checksum: %w", err)
	}
	actualSum, err := fileSHA256(downloadedPath)
	if err != nil {
		return "", fmt.Errorf("failed to verify update checksum: %w", err)
	}
	if !strings.EqualFold(expectedSum, actualSum) {
		return "", fmt.Errorf("update checksum mismatch for %s: expected %s, got %s", assetName, expectedSum, actualSum)
	}

	var targetBinaryPath string
	if isZip {
		extractedExe := filepath.Join(tempDir, "hosohoso.exe")
		if err := extractZipEntry(downloadedPath, "hosohoso.exe", extractedExe); err != nil {
			return "", fmt.Errorf("failed to extract hosohoso.exe: %w", err)
		}
		targetBinaryPath = extractedExe
	} else {
		if err := os.Chmod(downloadedPath, 0o755); err != nil {
			return "", fmt.Errorf("failed to mark update binary executable: %w", err)
		}
		targetBinaryPath = downloadedPath
	}

	currentExe, err := os.Executable()
	if err != nil {
		return "", fmt.Errorf("failed to determine current executable path: %w", err)
	}
	currentExe, err = filepath.EvalSymlinks(currentExe)
	if err != nil {
		return "", fmt.Errorf("failed to resolve executable symlinks: %w", err)
	}

	currentPID := os.Getpid()

	var scriptPath string
	if runtime.GOOS == "windows" {
		scriptPath = filepath.Join(tempDir, "update.bat")
		scriptContent := fmt.Sprintf(`@echo off
setlocal enabledelayedexpansion

set "PID=%d"
set "NEW_EXE=%s"
set "TARGET_EXE=%s"
set "TEMP_DIR=%s"

:wait_loop
timeout /t 1 /nobreak >nul
tasklist /fi "PID eq %%PID%%" 2>nul | find "%%PID%%" >nul
if not errorlevel 1 goto wait_loop

copy /y "%%NEW_EXE%%" "%%TARGET_EXE%%" >nul
if errorlevel 1 (
    timeout /t 2 /nobreak >nul
    copy /y "%%NEW_EXE%%" "%%TARGET_EXE%%" >nul
)

start "" "%%TARGET_EXE%%"

rd /s /q "%%TEMP_DIR%%" 2>nul
(goto) 2>nul & del "%%~f0"
`, currentPID, targetBinaryPath, currentExe, tempDir)

		if err := os.WriteFile(scriptPath, []byte(scriptContent), 0o755); err != nil {
			return "", fmt.Errorf("failed to write Windows update script: %w", err)
		}
	} else {
		scriptPath = filepath.Join(tempDir, "update.sh")
		scriptContent := fmt.Sprintf(`#!/bin/sh
PID=%d
NEW_EXE="%s"
TARGET_EXE="%s"
TEMP_DIR="%s"

while kill -0 "$PID" 2>/dev/null; do
    sleep 1
done

cp -f "$NEW_EXE" "$TARGET_EXE"
chmod +x "$TARGET_EXE"
"$TARGET_EXE" &

rm -rf "$TEMP_DIR"
rm -f "$0"
`, currentPID, targetBinaryPath, currentExe, tempDir)

		if err := os.WriteFile(scriptPath, []byte(scriptContent), 0o755); err != nil {
			return "", fmt.Errorf("failed to write Unix update script: %w", err)
		}
	}

	// Launch updater script in background when running the real application binary
	// (skip spawning replacement process if invoked within a test runner)
	if !strings.HasSuffix(strings.ToLower(currentExe), ".test.exe") && !strings.Contains(currentExe, "go-build") {
		if runtime.GOOS == "windows" {
			cmd := exec.Command("cmd.exe", "/c", scriptPath)
			if err := cmd.Start(); err != nil {
				return "", fmt.Errorf("failed to start updater script: %w", err)
			}
		} else {
			cmd := exec.Command("sh", scriptPath)
			if err := cmd.Start(); err != nil {
				return "", fmt.Errorf("failed to start updater script: %w", err)
			}
		}
	}

	succeeded = true
	return fmt.Sprintf("Update downloaded and staged at %s. Replacement script: %s", targetBinaryPath, scriptPath), nil
}
