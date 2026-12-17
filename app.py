import streamlit as st
import requests
import time
from datetime import datetime
import json
import pandas as pd

HOST = st.secrets["DATABRICKS_HOST"]
TOKEN = st.secrets["DATABRICKS_TOKEN"]
JOB_ID = int(st.secrets["DATABRICKS_JOB_ID"])                                   # رقم الـ Job من رابط المتصفح

headers = {"Authorization": f"Bearer {TOKEN}"}

st.title("تطبيق تحليل البيانات السحابي (Databricks + Spark)")

selected_tasks = st.multiselect(
    "اختر العمليات المطلوبة:",
    ["clean", "regression", "kmeans", "hourly", "corr"],
    default=["clean", "regression", "kmeans", "hourly", "corr"]
)

# زر التشغيل السريع على ملف التاكسي الموجود في السحابة
if st.button("تشغيل المهام على ملف NYC Taxi الجاهز في السحابة"):
    taxi_path = "/Volumes/workspace/default/my-data/task4_feature_analysis/yellow_tripdata_2026-10.parquet"
    output_dir = f"/Volumes/workspace/default/my-data/outputs/run_{int(time.time())}"
    run_res = requests.post(
        f"{HOST}/api/2.1/jobs/run-now",
        headers=headers,
        json={
            "job_id": JOB_ID,
            "notebook_params": {
                "file_path": taxi_path,
                "output_dir": output_dir,
                "tasks": ",".join(selected_tasks)
            }
        }
    )
    if run_res.status_code == 200:
        st.session_state["last_run_id"] = run_res.json()["run_id"]
        st.session_state["last_output_dir"] = output_dir
        st.success(f"تم إرسال الوظيفة على ملف التاكسي! Run ID: {st.session_state['last_run_id']}")
    else:
        st.error(run_res.text)

# 1. رفع الملف (بدون مسافات بادئة)
uploaded_file = st.file_uploader("ارفع ملف البيانات", type=["csv", "json", "parquet"])

if uploaded_file is not None:
    st.info(f"اسم الملف: {uploaded_file.name} | الحجم: {uploaded_file.size / 1024:.1f} KB")

    if st.button("رفع الملف وتشغيل الـ Job"):
        volume_path = f"/Volumes/workspace/default/my-data/{uploaded_file.name}"
        output_dir = f"/Volumes/workspace/default/my-data/outputs/run_{int(time.time())}"

        up_res = requests.put(
            f"{HOST}/api/2.0/fs/files{volume_path}",
            headers=headers,
            data=uploaded_file.getvalue()
        )

        if up_res.status_code in (200, 201, 204):
            st.success("تم رفع الملف إلى السحابة بنجاح!")
            run_res = requests.post(
                f"{HOST}/api/2.1/jobs/run-now",
                headers=headers,
                json={
                    "job_id": JOB_ID,
                    "notebook_params": {
                        "file_path": volume_path,
                        "output_dir": output_dir,
                        "tasks": "clean,regression,kmeans,hourly,corr"
                    }
                }
            )
            if run_res.status_code == 200:
                st.session_state["last_run_id"] = run_res.json()["run_id"]
                st.session_state["last_output_dir"] = output_dir
                st.success(f"تم إرسال الوظيفة! Run ID: {st.session_state['last_run_id']}")
            else:
                st.error(run_res.text)
        else:
            st.error(f"فشل رفع الملف: {up_res.status_code} - {up_res.text}")

# 2. متابعة حالة آخر وظيفة
if "last_run_id" in st.session_state:
    if st.button("تحديث حالة الوظيفة"):
        r = requests.get(
            f"{HOST}/api/2.1/jobs/runs/get",
            headers=headers,
            params={"run_id": st.session_state["last_run_id"]}
        ).json()
        state = r.get("state", {})
        st.write("الحالة:", state.get("life_cycle_state"), "| النتيجة:", state.get("result_state"))

        from datetime import datetime
import json

# 3. عرض النتائج وزر التنزيل عند نجاح الوظيفة
if "last_output_dir" in st.session_state and st.button("عرض وتحميل النتائج"):
    summary_path = f"{st.session_state['last_output_dir']}/summary.json"
    res_file = requests.get(f"{HOST}/api/2.0/fs/files{summary_path}", headers=headers)
    if res_file.status_code == 200:
        data = res_file.json()
        st.subheader("ملخص نتائج المعالجة والتحليل")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("الصفوف الخام", f"{data.get('rows_raw', 0):,}")
        c2.metric("بعد التنظيف", f"{data.get('rows_clean', 0):,}" if data.get("rows_clean") else "-")
        c3.metric("RMSE (التنبؤ)", data.get("rmse") if data.get("rmse") is not None else "-")
        c4.metric("Silhouette (K-Means)", data.get("silhouette") if data.get("silhouette") is not None else "-")

        if data.get("hourly_stats"):
            st.subheader("عدد الرحلات حسب ساعة اليوم")
            df_h = pd.DataFrame(data["hourly_stats"]).set_index("pickup_hour")
            st.bar_chart(df_h["total_trips"])

        if data.get("correlations"):
            st.subheader("تحليل الارتباط (Feature Analysis)")
            st.table(pd.DataFrame(list(data["correlations"].items()), columns=["العلاقة", "معامل الارتباط"]))

        st.download_button(
            label="تنزيل النتائج (JSON)",
            data=json.dumps(data, ensure_ascii=False, indent=2),
            file_name="spark_results.json",
            mime="application/json"
        )
    else:
        st.warning("النتائج غير جاهزة بعد أو لم يتم حفظ summary.json في هذا المسار.")
    # 4. سجل الوظائف السابقة (Job History)
    st.subheader("سجل الوظائف السابقة")
    if st.button("تحديث سجل الوظائف"):
        hist = requests.get(
            f"{HOST}/api/2.1/jobs/runs/list",
            headers=headers,
            params={"job_id": JOB_ID, "limit": 10}
        ).json()
        rows = []
        for run in hist.get("runs", []):
            st_time = run.get("start_time")
            en_time = run.get("end_time")
            state = run.get("state", {})
            rows.append({
                "Run ID": run.get("run_id"),
                "الحالة": state.get("life_cycle_state"),
                "النتيجة": state.get("result_state"),
                "وقت البدء": datetime.fromtimestamp(st_time / 1000).strftime("%Y-%m-%d %H:%M:%S") if st_time else "-",
                "وقت الانتهاء": datetime.fromtimestamp(en_time / 1000).strftime("%Y-%m-%d %H:%M:%S") if en_time else "-",
                "ملاحظة/خطأ": state.get("state_message", "")
            })
        st.dataframe(rows)