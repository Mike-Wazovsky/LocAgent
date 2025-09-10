from datasets import load_dataset
import re

def parse_diff(diff_text):
    files = []
    file_changes = []

    current_file = None

    for line in diff_text.splitlines():
        if line.startswith("diff --git"):
            # extract filename after a/
            match = re.search(r"diff --git a/(.*?) b/", line)
            if match:
                current_file = match.group(1)
                files.append(current_file)
                file_changes.append({
                    "file": current_file,
                    "hunks": []
                })
        elif line.startswith("@@") and current_file:
            # extract line numbers from hunk header
            match = re.search(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if match:
                file_changes[-1]["hunks"].append({
                    "line_start": int(match.group(2)),
                    "header": line
                })

    return files, file_changes

def extract_patch_info(instance_id_list, dataset_name="princeton-nlp/SWE-bench_Verified"):
    dataset = load_dataset(dataset_name, split="test")
    results = []

    for item in dataset:
        if item["instance_id"] not in instance_id_list:
            continue

        patch = item["patch"]
        files, hunks = parse_diff(patch)

        results.append({
            "instance_id": item["instance_id"],
            "problem_statement": item["problem_statement"],
            "repo": item["repo"],
            "base_commit": item["base_commit"],
            "files": files,
            "file_changes": hunks
        })

    return results

if __name__ == "__main__":
    TARGET_IDS = [
        "scikit-learn__scikit-learn-13328",
    # "django__django-11551", "sympy__sympy-19637",
                       # "django__django-12741", "django__django-12419", "django__django-13670",
                       # "matplotlib__matplotlib-23412", "scikit-learn__scikit-learn-12585", "django__django-15277",
                       # "django__django-9296", "django__django-11133", "sympy__sympy-16886", "sphinx-doc__sphinx-9367",
                       # "scikit-learn__scikit-learn-14894", "pytest-dev__pytest-10081", "django__django-17029",
                       # "pytest-dev__pytest-7982", "sphinx-doc__sphinx-9711", "django__django-14539",
                       # "django__django-16527", "django__django-16255", "django__django-14089", "astropy__astropy-13579",
                       # "sympy__sympy-16450", "astropy__astropy-7671"
    ]

    info = extract_patch_info(TARGET_IDS)


    for inst in info:
        print(f"\n🔹 Instance: {inst['instance_id']}")
        print(f"Issue: {inst['problem_statement']}")
        # print(f"Repo: {inst['repo']}")
        # print(f"Files changed: {inst['files']}")
        # for fc in inst["file_changes"]:
        #     print(f"  File: {fc['file']}")
        #     for hunk in fc["hunks"]:
        #         print(f"    Hunk starts at line {hunk['line_start']}: {hunk['header']}")
