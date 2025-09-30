import os
from datetime import datetime

TEMPLATE_PATH = "../templates/work-effort-template.md"
ACTIVE_PATH = "../active/"

def create_work_effort(title, assignee, priority, due_date):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    filename_timestamp = datetime.now().strftime("%Y%m%d%H%M")
    filename = f"{filename_timestamp}_{title.lower().replace(' ', '_')}.md"
    file_path = os.path.join(ACTIVE_PATH, filename)

    with open(TEMPLATE_PATH, "r") as template_file:
        content = template_file.read()

    content = content.replace("{{title}}", title)
    content = content.replace("{{status}}", "active")
    content = content.replace("{{priority}}", priority)
    content = content.replace("{{assignee}}", assignee)
    content = content.replace("{{created}}", timestamp)
    content = content.replace("{{last_updated}}", timestamp)
    content = content.replace("{{due_date}}", due_date)

    with open(file_path, "w") as new_file:
        new_file.write(content)

    print(f"🚀 New work effort created at: {file_path}")

if __name__ == "__main__":
    print("Create a New Work Effort:")
    title = input("Enter title: ")
    assignee = input("Enter assignee: ")
    priority = input("Enter priority (low, medium, high, critical): ")
    due_date = input("Enter due date (YYYY-MM-DD): ")

    create_work_effort(title, assignee, priority, due_date)