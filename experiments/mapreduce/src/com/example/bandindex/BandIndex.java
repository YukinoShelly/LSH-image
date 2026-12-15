package com.example.bandindex;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Counter;
import org.apache.hadoop.mapreduce.CounterGroup;
import org.apache.hadoop.mapreduce.Counters;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

/**
 * LSH 建桶的 MapReduce 对照 —— 课程实验 1 的 InvertedIndex 改写版（E12）。
 *
 * <p>用法（与实验 1 同形）：
 * <pre>
 *   hadoop jar band-index.jar com.example.bandindex.BandIndex &lt;input&gt; &lt;output&gt;
 * </pre>
 *
 * <p>与实验 1 的对应关系：
 * <ul>
 *   <li>键从「单词 Text」换成「带签名整数 LongWritable」，即 {@code (b << R) | code}；</li>
 *   <li>值从「文档名 Text」换成「图 id LongWritable」；</li>
 *   <li>Reducer 不变：聚合成 posting list（这里输出 {@code bandKey<TAB>id1,id2,...}）。</li>
 * </ul>
 *
 * <p>Reducer 数量默认交给集群（MR1 默认 1，可由 {@code -D mapred.reduce.tasks=N} 覆盖）。
 * 建桶这一步没有 key 倾斜以外的聚合需求，因此不设 Combiner：posting list 需要完整成员，
 * 提前合并只会多一次列表拼接。任务结束时把主要计数器打到 stdout，供
 * {@code experiments/e12_mapreduce.py} 解析，与 Spark 侧的 Stage/Shuffle 账并列比较。
 */
public class BandIndex {

    /** 自定义计数器：记录「发出了多少对」「写入了多少桶」「有多少坏行」。 */
    public enum BandCounters {
        PAIRS_EMITTED,
        BUCKETS_WRITTEN,
        MALFORMED_LINES
    }

    public static void main(String[] args) throws Exception {
        if (args.length < 2) {
            System.err.println("Usage: hadoop jar band-index.jar "
                    + "com.example.bandindex.BandIndex <input> <output> [reducers]");
            System.exit(1);
        }
        Configuration conf = new Configuration();
        if (args.length >= 3) {
            // Reducer 数量由参数给，而不是靠 hadoop 命令行的 -D：
            // `hadoop jar` 之后的 -D 会被当作作业参数，不生效。不给则用集群默认
            // （MR1 是 1 个），与课程实验 1 锁定 1 个 Reducer 的做法一致。
            conf.setInt("mapred.reduce.tasks", Integer.parseInt(args[2]));
        }
        Job job = new Job(conf, "BandIndex");
        job.setJarByClass(BandIndex.class);
        job.setMapperClass(BandIndexMapper.class);
        job.setReducerClass(BandIndexReducer.class);
        job.setMapOutputKeyClass(LongWritable.class);
        job.setMapOutputValueClass(LongWritable.class);
        job.setOutputKeyClass(LongWritable.class);
        job.setOutputValueClass(Text.class);

        FileInputFormat.addInputPath(job, new Path(args[0]));
        Path output = new Path(args[1]);
        FileSystem fs = output.getFileSystem(conf);
        if (fs.exists(output)) {
            fs.delete(output, true);
        }
        FileOutputFormat.setOutputPath(job, output);

        long started = System.currentTimeMillis();
        boolean success = job.waitForCompletion(true);
        long elapsed = System.currentTimeMillis() - started;

        Counters counters = job.getCounters();
        System.out.println("E12_RESULT elapsed_ms=" + elapsed);
        // 直接遍历所有组，不猜组名：Hadoop 1.2.1 的计数器分组名与 2.x 不同
        // （这里是 org.apache.hadoop.mapred.Task$Counter 这类旧名字，
        // 自定义 enum 又挂在 <类名>$<枚举名> 下），照固定名单去找会全部读到 0。
        // 输出成 "<组名>.<计数器名>=<值>"，由 experiments/e12_mapreduce.py 解析。
        for (String groupName : counters.getGroupNames()) {
            CounterGroup group = counters.getGroup(groupName);
            for (Counter counter : group) {
                System.out.println("E12_COUNTER " + groupName + "."
                        + counter.getName() + "=" + counter.getValue());
            }
        }
        System.exit(success ? 0 : 1);
    }
}
