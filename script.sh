PATH_TO_DIC_DEMO=/media/hcchen/backup/ericyin/Wind-turbine/visual-mic_new

VIDEO_NAMES=('cookiebag_0719' 'newspaper2_0719' 'newspaper_0719' 'wood_0719' 'al_0719' 'plasticbag_0719' 'xi_0719' 'fatpaper_0719')  
VIDEO_TYPES=('mp4')
FPS_VALUES=(2200)




for i in "${!VIDEO_NAMES[@]}"; do
        VIDEO_NAME=${VIDEO_NAMES[$i]}
        echo "Start: $VIDEO_NAME"
        source activate wind10
        python $PATH_TO_DIC_DEMO/video2sound.py \
                --input_video $PATH_TO_DIC_DEMO/data/$VIDEO_NAME.$VIDEO_TYPES \
                --output $PATH_TO_DIC_DEMO/result/0719/$VIDEO_NAME/sound.wav \
                --sampling-rate $FPS_VALUES \
                --use-hard-cutoff \
                --use-bandpass \
                --bandpass-low 150 \
                --bandpass-high 400 \
                # --use-lucas-kanade \
                # --window-size 15 \

        echo "Done: $VIDEO_NAME"
        echo "-------------------"
done

echo "All done"