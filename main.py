from analyzer import (
    load_and_process_data,
    train_and_predict_performance,
    generate_report_and_charts,
)


def run_pipeline(
    input_csv: str = "data/employee_performance.csv",
    output_csv: str = "performance_report.csv",
) -> None:
    df = load_and_process_data(input_csv)
    df = train_and_predict_performance(df)
    generate_report_and_charts(df)

    df.to_csv(output_csv, index=False)
    print(f"Saved full performance report to {output_csv}")


if __name__ == "__main__":
    run_pipeline()
  
