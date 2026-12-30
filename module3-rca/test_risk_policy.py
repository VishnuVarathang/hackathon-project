import rca_analyzer as rca

low_disk = rca.enforce_risk_policy(
    rca.RootCauseReport(
        error_signature="DISK_LOG_BLOAT",
        error_category="DISK_FULL_LOG_BLOAT",
        risk_level="LOW",
        next_step="GITOPS_REMEDIATION_4B",
        root_cause_summary="Rotating log files grew quickly under /var/log.",
        evidence_from_logs=["sample log line"],
        recommended_action="Archive old logs and restart logging daemon.",
        confidence=0.92,
    )
)
assert low_disk.risk_level == "LOW" and low_disk.next_step == "GITOPS_REMEDIATION_4B"

forced_high = rca.enforce_risk_policy(
    rca.RootCauseReport(
        error_signature="APP_OOM_LEAK",
        error_category="MEMORY_LEAK",
        risk_level="LOW",
        next_step="GITOPS_REMEDIATION_4B",
        root_cause_summary="Memory climbed steadily before OOM kill.",
        evidence_from_logs=["Out of memory: Killed process"],
        recommended_action="Escalate to engineer before restarting or patching.",
        confidence=1.4,
    )
)
assert forced_high.risk_level == "HIGH"
assert forced_high.next_step == "EMAIL_APPROVAL_4A"
assert forced_high.confidence == 1.0

print("low_disk ->", low_disk.risk_level, low_disk.next_step)
print("forced_high ->", forced_high.risk_level, forced_high.next_step)
print("All Module 3 risk policy tests passed.")
